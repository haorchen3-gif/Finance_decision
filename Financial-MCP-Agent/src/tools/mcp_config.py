

SERVER_CONFIGS = {
    "a_share_mcp_v2": {  
        "command": "uv", 
        "args": [
            "run",  
            "--directory",
            r"C:\\Users\\21046\\Desktop\\Finance_decision\\a-share-mcp-is-just-i-need",  # 修改为a-share-mcp-is-just-i-need项目（即MCP服务器）的路径
            "python",  
            "mcp_server.py"  # MCP服务器脚本
        ],
        "transport": "stdio",
    }
}
