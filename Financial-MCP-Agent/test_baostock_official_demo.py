"""Run Baostock's official K-line demo with macOS-friendly diagnostics."""

import platform
import socket
import time
from importlib.metadata import version

import baostock as bs
import pandas as pd
from baostock.common import contants as constants


TIMEOUT_SECONDS = 10


def print_connection_diagnostic() -> None:
    """Expose the socket error hidden by baostock 0.8.9."""
    host = constants.BAOSTOCK_SERVER_IP
    port = constants.BAOSTOCK_SERVER_PORT
    print("\n--- Raw socket diagnostic ---", flush=True)
    print(f"server={host}:{port}", flush=True)
    print(f"resolved_ip={socket.gethostbyname(host)}", flush=True)

    started = time.monotonic()
    connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    connection.settimeout(TIMEOUT_SECONDS)
    try:
        connection.connect((host, port))
        print(
            f"tcp_connect=success elapsed={time.monotonic() - started:.2f}s",
            flush=True,
        )
    except Exception as error:
        print(
            "tcp_connect=failed "
            f"elapsed={time.monotonic() - started:.2f}s "
            f"exception={type(error).__name__}: {error!r}",
            flush=True,
        )
    finally:
        connection.close()


def run_official_demo() -> int:
    """Run the API calls from Baostock's bundled demo_A_stock_k_data.py."""
    print("--- Environment ---", flush=True)
    print(f"platform={platform.platform()}", flush=True)
    print(f"python={platform.python_version()}", flush=True)
    print(f"baostock={version('baostock')}", flush=True)

    socket.setdefaulttimeout(TIMEOUT_SECONDS)
    started = time.monotonic()
    login_result = bs.login()
    print("\n--- Official demo: login ---", flush=True)
    print(f"elapsed={time.monotonic() - started:.2f}s", flush=True)
    print(f"error_code={login_result.error_code}", flush=True)
    print(f"error_msg={login_result.error_msg}", flush=True)

    if login_result.error_code != "0":
        print("K-line query skipped because login failed.", flush=True)
        return 1

    try:
        query_result = bs.query_history_k_data_plus(
            "sh.600000",
            (
                "date,code,open,high,low,close,preclose,volume,amount,"
                "adjustflag,turn,tradestatus,pctChg,peTTM,pbMRQ,psTTM,"
                "pcfNcfTTM,isST"
            ),
            start_date="2017-06-01",
            end_date="2017-06-10",
            frequency="d",
            adjustflag="3",
        )
        print("\n--- Official demo: query_history_k_data_plus ---", flush=True)
        print(f"error_code={query_result.error_code}", flush=True)
        print(f"error_msg={query_result.error_msg}", flush=True)

        rows = []
        while query_result.error_code == "0" and query_result.next():
            rows.append(query_result.get_row_data())
        result = pd.DataFrame(rows, columns=query_result.fields)
        print(f"rows={len(result)}", flush=True)
        if not result.empty:
            print(result.head().to_string(index=False), flush=True)
        return 0 if query_result.error_code == "0" else 2
    finally:
        bs.logout()


if __name__ == "__main__":
    demo_status = run_official_demo()
    if demo_status != 0:
        print_connection_diagnostic()
    raise SystemExit(demo_status)
