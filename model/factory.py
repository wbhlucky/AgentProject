from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.embeddings import Embeddings
from langchain_community.chat_models.tongyi import BaseChatModel
from langchain_community.chat_models.tongyi import ChatTongyi
from utils.config_handler import rag_conf
from typing import Optional
from abc import ABC,abstractmethod
from langchain_community.document_compressors.dashscope_rerank import DashScopeRerank

class BaseModelFactory(ABC):
    @abstractmethod
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        pass

class ChatModelFactory(BaseModelFactory):
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        return ChatTongyi(model=rag_conf["chat_model_name"],temperature=rag_conf["chat_model_temperature"] )


class EmbeddingsFactory(BaseModelFactory):
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        return DashScopeEmbeddings(
        model=rag_conf["embedding_model_name"])

# 在 BaseModelFactory 下方或末尾添加 RerankFactory
class RerankFactory(BaseModelFactory):
    def generator(self) -> Optional[DashScopeRerank]:
        # 注意：确认你的 rag_conf 中有 rerank_model_name，通常是 'gte-rerank'
        # 如果没有，可以直接写死 "gte-rerank"
        model_name = rag_conf.get("rerank_model_name", "gte-rerank")
        return DashScopeRerank(model=model_name, top_n=3) # top_n 是最后给 LLM 的文档数

chat_model = ChatModelFactory().generator()
embed_model = EmbeddingsFactory().generator()
reranker = RerankFactory().generator() # 新增这一行