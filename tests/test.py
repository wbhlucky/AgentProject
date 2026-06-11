import requests

def test_stream():
    url = "http://127.0.0.1:8000/v1/chat/stream"
    data = {
        "question": "扫地机器人我发正常开机怎么办，给我五百字的回复",
        "deep_thought": False,
        "user_location": "杭州"
    }
    # stream=True 是必须的
    with requests.post(url, json=data, stream=True) as r:
        for line in r.iter_lines():
            if line:
                print(f"收到数据: {line.decode('utf-8')}")

test_stream()