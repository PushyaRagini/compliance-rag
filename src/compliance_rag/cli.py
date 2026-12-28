"""Command line: ask a question, check the audit log, or make an API key."""

import argparse
import secrets
import sys

from .access import UserStore, hash_key
from .audit import AuditLog
from .config import Settings


def main() -> None:
    parser = argparse.ArgumentParser(prog="compliance-rag")
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    ask.add_argument("--key", default="demo-guest", help="API key (default: demo-guest)")
    sub.add_parser("verify-audit", help="check that the audit log was not changed")
    sub.add_parser("hash-key", help="create a new API key and its hash")
    args = parser.parse_args()
    settings = Settings.from_env()

    if args.command == "hash-key":
        key = secrets.token_urlsafe(32)
        print(f"API key (give to the user, shown once): {key}")
        print(f'Put in config/users.json:  "key_sha256": "{hash_key(key)}"')
    elif args.command == "verify-audit":
        ok, message = AuditLog(settings.audit_file, settings.audit_key).verify()
        print(("OK: " if ok else "FAILED: ") + message)
        sys.exit(0 if ok else 1)
    else:
        from .pipeline import CompliancePipeline

        user = UserStore(settings.users_file).authenticate(args.key)
        if user is None:
            sys.exit("unknown API key")
        result = CompliancePipeline(settings).ask(args.question, user)
        print(f"[{result.decision}] confidence {result.confidence:.2f}\n\n{result.answer}")
        if result.sources:
            print("\nSources")
        for s in result.sources:
            print(f"  [{s.number}] {s.citation}: {s.heading}")


if __name__ == "__main__":
    main()
