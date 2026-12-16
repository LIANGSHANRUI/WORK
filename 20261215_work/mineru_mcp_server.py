"""将 test2.py 的 MinerU 解析方法封装为 MCP（Model Context Protocol）服务。

默认使用 stdio 传输，可由 Claude Desktop、Cursor、Cherry Studio 等支持 MCP 的客户端直接拉起：

    python mineru_mcp_server.py
    python mineru_mcp_server.py --transport streamable-http --host 127.0.0.1 --port 8765

MCP 客户端配置示例（mcpServers）：
    {
      "mcpServers": {
        "mineru": {
          "command": "C:\\Users\\Student\\Desktop\\model\\.venv\\Scripts\\python.exe",
          "args": ["C:\\Users\\Student\\Desktop\\model\\20261215\\minerU\\mineru_mcp_server.py"]
        }
      }
    }
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Literal

from mcp.server.mcpserver import Context, MCPServer
from mineru.parser import MinerUApiParser
from mineru.parser.writer import FileBasedDataWriter

DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_TIER = "flash"
DEFAULT_PAGE_RANGE = "1-20"

server = MCPServer(
    name="mineru-parser",
    instructions=(
        "MinerU 文档解析 MCP 服务：调用本地或远程 MinerU API 将 PDF/图片/Office 等文档解析为 Markdown，"
        "可选择把结果（Markdown、图片、中间 JSON）保存到本地目录。"
    ),
)


@server.tool(
    description=(
        "使用 MinerU API 解析文档（如 PDF）并返回 Markdown 文本；默认会把结果保存到本地输出目录。"
        "默认参数与 test2.py 保持一致：api_url=http://127.0.0.1:8000, tier=flash, "
        "include_images=True, page_range='1-20'（传空字符串表示解析全部页面）。"
    ),
)
async def mineru_parse_pdf(
    file_path: str,
    output_dir: str | None = None,
    api_url: str = DEFAULT_API_URL,
    tier: str = DEFAULT_TIER,
    page_range: str = DEFAULT_PAGE_RANGE,
    include_images: bool = True,
    api_key: str | None = None,
    ocr_mode: Literal["auto", "txt", "ocr"] | None = None,
    ctx: Context = None,  # type: ignore[assignment]  # MCP 框架自动注入，无需客户端传参
) -> str:
    """调用 MinerUApiParser 解析文档，返回 Markdown 并保存结果文件。

    Args:
        file_path: 待解析文档的本地路径（如 PDF 绝对路径或相对当前工作目录的路径）。
        output_dir: 结果保存目录；留空时默认保存到 ./output/<文档文件名>/。
        api_url: MinerU API 服务地址，默认 http://127.0.0.1:8000。
        tier: MinerU API 档位，如 flash、standard 等，默认 flash。
        page_range: 页码范围（仅 PDF 生效），如 "1-20"；传空字符串解析全部页面。
        include_images: 是否把图片内联到解析结果中，默认 True。
        api_key: API 密钥；留空时读取环境变量 MINERU_API_KEY。
        ocr_mode: OCR 模式，可选 auto / txt / ocr；留空使用服务端默认值。
    """
    pdf_path = Path(file_path).expanduser().resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"文件不存在: {pdf_path}")

    statuses: list[str] = []

    def on_status(status: str) -> None:
        """同步状态回调：记录状态，并通过 MCP 日志通知客户端。"""
        statuses.append(str(status))
        if ctx is not None:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(ctx.info(f"MinerU 任务状态: {status}"))
            except RuntimeError:
                pass

    parser = MinerUApiParser(
        api_url=api_url,
        api_key=api_key,
        tier=tier,
        ocr_mode=ocr_mode,
        include_images=include_images,
    )

    try:
        result = await parser.parse_async(
            str(pdf_path),
            page_range=page_range,
            status_callback=on_status if ctx is not None else None,
            cancel_on_cancel=True,
        )
    except Exception as exc:  # noqa: BLE001 - 转为清晰的工具错误返回给 MCP 客户端
        raise RuntimeError(f"MinerU 解析失败: {type(exc).__name__}: {exc}") from exc

    markdown = result.markdown()

    save_root = (
        Path(output_dir).expanduser()
        if output_dir
        else Path.cwd() / "output" / pdf_path.stem
    ).resolve()
    try:
        result.save(FileBasedDataWriter(str(save_root)))
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"解析成功但保存结果失败: {type(exc).__name__}: {exc}") from exc

    footer = [f"已保存解析结果到: {save_root}"]
    if statuses:
        footer.append(f"任务状态流转: {' -> '.join(statuses)}")
    return f"{markdown}\n\n---\n> " + "\n> ".join(footer)


@server.tool(description="查询 MinerU API 服务的当前用量信息，返回 JSON 文本。")
async def mineru_get_usage(
    api_url: str = DEFAULT_API_URL,
    api_key: str | None = None,
) -> str:
    """查询 MinerU API 用量。

    Args:
        api_url: MinerU API 服务地址，默认 http://127.0.0.1:8000。
        api_key: API 密钥；留空时读取环境变量 MINERU_API_KEY。
    """
    parser = MinerUApiParser(api_url=api_url, api_key=api_key)
    try:
        usage = await parser.get_usage_async()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"查询 MinerU 用量失败: {type(exc).__name__}: {exc}") from exc
    return json.dumps(usage, ensure_ascii=False, indent=2)


def main() -> None:
    arg_parser = argparse.ArgumentParser(description="MinerU Parser MCP 服务")
    arg_parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
        help="MCP 传输方式，默认 stdio",
    )
    arg_parser.add_argument("--host", default="127.0.0.1", help="HTTP 传输监听地址")
    arg_parser.add_argument("--port", type=int, default=8765, help="HTTP 传输端口（默认 8765，避免与 8000 端口的 MinerU API 冲突）")
    args = arg_parser.parse_args()

    if args.transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
