import os
import pickle
from langchain_core.documents import Document
from utils.path_tool import get_abs_path
from utils.file_handler import pdf_loader,txt_loader,listdir_with_allowed_type,get_file_md5_hex
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils.config_handler import chroma_conf
from model.factory import embed_model
from utils.logger_handler import logger

from langchain_community.retrievers import BM25Retriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.documents import Document


class HybridRetriever:
    """
    轻量混合召回器：向量召回 + BM25 召回合并去重。

    说明：不同 LangChain 版本中 `EnsembleRetriever` 的位置/可用性差异较大，
    这里用一个稳定的本地实现，避免依赖漂移导致无法运行/测试。
    """

    def __init__(self, *, vector_retriever, bm25_retriever, k: int = 15):
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.k = k

    def invoke(self, query: str):
        vector_docs = self.vector_retriever.invoke(query) if self.vector_retriever else []
        bm25_docs = self.bm25_retriever.invoke(query) if self.bm25_retriever else []

        merged: list[Document] = []
        seen = set()

        def push(d: Document):
            key = (d.page_content or "").strip()
            if not key or key in seen:
                return
            seen.add(key)
            merged.append(d)

        # 交错合并，保证两路召回都有覆盖
        for i in range(max(len(vector_docs), len(bm25_docs))):
            if i < len(vector_docs):
                push(vector_docs[i])
            if i < len(bm25_docs):
                push(bm25_docs[i])
            if len(merged) >= self.k:
                break

        return merged[: self.k]

class VectorStoreService(object):
    def __init__(self):
        # 1. 向量库初始化
        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],
            embedding_function=embed_model,
            persist_directory=chroma_conf["persist_directory"]
        )

        # 2. 分词器初始化 (保留原有逻辑)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"],
            chunk_overlap=chroma_conf["chunk_overlap"],
            separators=chroma_conf["separators"],
            length_function=len
        )

        # 3. Reranker 改为懒加载 + 可开关，避免服务首问被模型下载/加载阻塞
        # 默认关闭 HF 精排，需显式设置 ENABLE_HF_RERANK=1 才启用
        self.enable_hf_rerank = os.getenv("ENABLE_HF_RERANK", "0") == "1"
        self.rerank_model = None

        # 定义 BM25 索引的本地持久化路径
        self.bm25_path = get_abs_path(chroma_conf.get("bm25_index_path", "data/bm25_index.pkl"))
        self.bm25_retriever = None

        # 初始化时尝试从本地加载，避免每次 get_hybrid_retriever 都去读 DB
        self._load_bm25_from_disk()

    def _load_bm25_from_disk(self):
        """从磁盘加载缓存的 BM25 索引"""
        if os.path.exists(self.bm25_path):
            try:
                with open(self.bm25_path, "rb") as f:
                    self.bm25_retriever = pickle.load(f)
                logger.info(f"[BM25] 成功从本地加载索引缓存: {self.bm25_path}")
            except Exception as e:
                logger.error(f"[BM25] 加载缓存失败: {e}")
                self.bm25_retriever = None

    def _update_bm25_index(self):
        """强制重新构建 BM25 索引并持久化"""
        logger.info("[BM25] 正在重新构建全局索引...")
        all_docs = self.get_all_documents_from_db()
        if all_docs:
            # 构建新的 BM25 对象
            new_bm25 = BM25Retriever.from_documents(all_docs)
            new_bm25.k = 15
            # 序列化到本地
            with open(self.bm25_path, "wb") as f:
                pickle.dump(new_bm25, f)
            self.bm25_retriever = new_bm25
            logger.info("[BM25] 全局索引构建完成并已持久化至磁盘")

    def get_all_documents_from_db(self):
        """
        从 Chroma 中提取所有已存入的文档片，用于初始化 BM25
        这是大厂面试常问的：如果不重新扫描文件，如何获取 BM25 所需的全量语料？
        """
        res = self.vector_store.get()
        docs = [
            Document(page_content=content, metadata=metadata)
            for content, metadata in zip(res['documents'], res['metadatas'])
        ]
        return docs

    def get_hybrid_retriever(self):
        """
        构建混合检索器：向量(语义) + BM25(关键词)
        """
        # --- 关键修正：不再在这里实时 get_all_documents_from_db ---

        # 1. 检查 BM25 是否已就绪（内存或磁盘）
        if self.bm25_retriever is None:
            logger.info("[BM25] 内存/磁盘无索引，尝试实时构建...")
            self._update_bm25_index()

        # 2. 向量路径
        vector_retriever = self.vector_store.as_retriever(search_kwargs={"k": 15})

        # 3. 如果还是没有 BM25（说明库里真的没数据），则降级
        if self.bm25_retriever is None:
            logger.warning("知识库为空，降级为单路向量检索")
            return vector_retriever

        # 4. 合并召回
        logger.info("[Retriever] 构建混合召回器 (使用已缓存的 BM25)")
        return HybridRetriever(vector_retriever=vector_retriever, bm25_retriever=self.bm25_retriever, k=15)

    def _get_rerank_model(self):
        if not self.enable_hf_rerank:
            return None

        if self.rerank_model is None:
            logger.info("[Init] 懒加载 HuggingFaceCrossEncoder Reranker...")
            self.rerank_model = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base")
        return self.rerank_model

    def rerank(self, query: str, docs: list[Document]):
        """
        对召回的结果进行二次精排 (Cross-Encoder)
        失败时自动降级为召回原顺序，避免请求链路被中断。
        """
        if not docs:
            return []

        try:
            rerank_model = self._get_rerank_model()
            if rerank_model is None:
                logger.info("[Rerank] ENABLE_HF_RERANK 未开启，跳过 Cross-Encoder 精排")
                return docs[:chroma_conf["k"]]

            logger.info(f"[Rerank] 正在对 {len(docs)} 条召回结果进行精排...")
            pairs = [[query, doc.page_content] for doc in docs]
            scores = rerank_model.score(pairs)

            for i, doc in enumerate(docs):
                doc.metadata["rerank_score"] = float(scores[i])

            docs.sort(key=lambda x: x.metadata["rerank_score"], reverse=True)
            return docs[:chroma_conf["k"]]
        except Exception as e:
            logger.exception(f"[Rerank] 精排失败，自动降级为召回原顺序: {e}")
            return docs[:chroma_conf["k"]]

    def load_document(self):
        """
        保留原有 MD5 去重逻辑，将文件存入向量库
        """
        scan_path = get_abs_path(chroma_conf["data_path"])
        logger.info(f"【数据入库】扫描路径: {scan_path}")
        has_new_data = False  # 标记位
        stats = {
            "scan_path": scan_path,
            "scanned_files": 0,
            "skipped_existing": 0,
            "ingested_files": 0,
            "errors": 0,
            "bm25_rebuilt": False,
        }

        def check_md5(md5_for_check: str):
            md5_path = get_abs_path(chroma_conf["md5_hex_store"])
            if not os.path.exists(md5_path):
                open(md5_path, "w", encoding="utf-8").close()
                return False
            with open(md5_path, "r", encoding="utf-8") as f:
                return md5_for_check in [line.strip() for line in f.readlines()]

        def save_md5(md5_for_check: str):
            with open(get_abs_path(chroma_conf["md5_hex_store"]), "a", encoding="utf-8") as f:
                f.write(md5_for_check + "\n")

        allowed_files_path = listdir_with_allowed_type(
            scan_path,
            tuple(chroma_conf["allow_knowledge_type"])
        )

        for path in allowed_files_path:
            stats["scanned_files"] += 1
            md5_hex = get_file_md5_hex(path)
            if check_md5(md5_hex):
                logger.info(f"[Skip] {path} 已存在")
                stats["skipped_existing"] += 1
                continue

            try:
                # 这里的加载逻辑复用你原来的代码
                if path.endswith(".pdf"):
                    documents = pdf_loader(path)
                elif path.endswith(".txt"):
                    documents = txt_loader(path)
                else:
                    continue

                if not documents: continue
                split_document = self.splitter.split_documents(documents)

                self.vector_store.add_documents(split_document)
                save_md5(md5_hex)
                has_new_data = True  # 只要有一个文件入库成功，就标记
                stats["ingested_files"] += 1
                logger.info(f"[Success] {path} 入库成功")
            except Exception as e:
                logger.error(f"[Error] {path} 失败: {e}")
                stats["errors"] += 1

        # --- 关键优化：只有数据变了，才重新跑最耗时的全局索引构建 ---
        if has_new_data:
            self._update_bm25_index()
            stats["bm25_rebuilt"] = True

        stats["has_new_data"] = has_new_data
        return stats


if __name__ == '__main__':
    vs = VectorStoreService()
    # 1. 入库 (会自动判断是否更新 BM25 缓存)
    vs.load_document()
    # 2. 获取混合检索器
    hybrid_retriever = vs.get_hybrid_retriever()
    # 3. 测试流程：混合召回 -> 重排序
    query = "机器人迷路了怎么办"
    # 步骤 A: 召回
    initial_docs = hybrid_retriever.invoke(query)
    print(f"召回了 {len(initial_docs)} 条相关文档")
    # 步骤 B: 精排
    final_docs = vs.rerank(query, initial_docs)
    for i, r in enumerate(final_docs):
        # 打印出精排分数，方便观察效果
        score = r.metadata.get("rerank_score", "N/A")
        print(f"Rank {i + 1} [Score: {score}]: {r.page_content[:100]}...")
        print("-" * 20)


