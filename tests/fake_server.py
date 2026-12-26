"""A pretend vLLM server: streams made-up tokens at a fixed pace. Only for testing the scripts."""
import asyncio, json, sys, time
from http import HTTPStatus

served = [0, 0]      # finished requests of two pretend copies, taking turns

async def handle(r, w):
    try:
        head = await r.readuntil(b"\r\n\r\n")
        size = next((int(l.split(b":")[1]) for l in head.split(b"\r\n") if l.lower().startswith(b"content-length")), 0)
        body = json.loads(await r.readexactly(size)) if size else {}
        if head.startswith(b"GET /metrics"):
            text = "".join(f'vllm:request_success_total{{engine="{i}",finished_reason="{why}",model_name="bench"}} {n}\n' for i, c in enumerate(served) for why, n in (("stop", 0.0), ("length", float(c)))).encode()
            w.write(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % len(text) + text); await w.drain(); return
        if not head.startswith(b"POST /v1/completions"):
            w.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"); await w.drain(); return
        assert body["model"] == "bench", body["model"]
        w.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
        await asyncio.sleep(.03)
        n = body["max_tokens"]
        served[sum(served) % 2] += 1
        for i in range(n):
            w.write(b"data: " + json.dumps({"id": "x", "choices": [{"index": 0, "text": "a ", "finish_reason": "length" if i == n - 1 else None}]}).encode() + b"\n\n")
            await w.drain(); await asyncio.sleep(.002)
        w.write(b"data: " + json.dumps({"id": "x", "choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": n}}).encode() + b"\n\ndata: [DONE]\n\n")
        await w.drain()
    except (asyncio.IncompleteReadError, ConnectionError):
        pass
    finally:
        w.close()

async def main():
    async with await asyncio.start_server(handle, "127.0.0.1", int(sys.argv[1])) as s:
        await s.serve_forever()
asyncio.run(main())
