"""Optional paid text-only veto, run with the local jev-mcp interpreter."""
import asyncio
import json
from pathlib import Path
import sys


async def check(home, state):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=sys.executable, args=[str(home / "scripts/run_jev_mcp.py")],
                                   cwd=str(home), env={"JEV_ENV_FILE": str(home / ".env")})
    async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as session:
        await session.initialize()
        result = await session.call_tool("jev_noul", {
            "state": state,
            "instructions": "Do these anonymous visual reports consistently support the proposed label "
                            "without contradictory subject identity, presence, or visible-eye evidence? "
                            "Uncertainty, conflicting anatomical sides or missing birds count against support.",
        })
        if result.isError:
            raise ValueError("Jev unavailable")
        envelope = result.structuredContent or json.loads(result.content[0].text)
        if not envelope["ok"]:
            raise ValueError("Jev rejected request")
        answer = envelope["result"]
        return dict(model=answer["model"], support=answer["answers"]["answer"]["noul"], usage=answer.get("usage"))


if __name__ == "__main__":
    print(json.dumps(asyncio.run(check(Path(sys.argv[1]), json.load(sys.stdin))), allow_nan=False))
