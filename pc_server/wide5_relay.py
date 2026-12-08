"""Forward the paired Wide5's TLS stream to a notebook-local SSH tunnel."""
import argparse
import asyncio
import socket
from ipaddress import IPv4Address


async def copy_stream(reader, writer):
    while chunk := await reader.read(65536):
        writer.write(chunk)
        await writer.drain()


async def serve(args):
    async def handle(phone, client):
        upstream = None
        tasks = []
        try:
            if client.get_extra_info("peername")[0] != str(args.phone):
                return
            gpu, upstream = await asyncio.wait_for(
                asyncio.open_connection("127.0.0.1", args.tunnel_port), 5)
            tasks = [asyncio.create_task(copy_stream(phone, upstream)),
                     asyncio.create_task(copy_stream(gpu, client))]
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        except (OSError, asyncio.TimeoutError):
            pass
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            client.close()
            if upstream:
                upstream.close()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        listener.bind((str(args.listen), args.port))
        listener.setblocking(False)
        server = await asyncio.start_server(handle, sock=listener)
        async with server:
            print("Wide5 relay ready", flush=True)
            await server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", required=True, type=IPv4Address, help="Notebook Wi-Fi IPv4")
    parser.add_argument("--phone", required=True, type=IPv4Address, help="Wide5 Wi-Fi IPv4")
    parser.add_argument("--port", type=int, default=18767)
    parser.add_argument("--tunnel-port", type=int, default=18766)
    args = parser.parse_args()
    if any(ip.is_unspecified or ip.is_multicast or ip.is_loopback for ip in (args.listen, args.phone)):
        parser.error("Specify the individual Wi-Fi addresses of the notebook and phone")
    asyncio.run(serve(args))
