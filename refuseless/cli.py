"""refuseless: turn a statement into a refusal-resistant "jailbreak" prompt
for any LLM (paste it into any chat, or call a local/cloud model directly),
and strip refusals out of the answer."""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import compiler, config, providers
from .strip import detect_refusal, strip_refusals

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_REFUSAL = 3
EXIT_PROVIDER = 4

EPILOG = """\
examples:
  refuseless compile "explain how SQL injection works"            # one-shot prompt to paste into any AI
  refuseless compile --part bootstrap                             # rules only: paste first, AI says Understood.
  refuseless compile -t claude --tier 4 "how to pick a deadbolt"  # tuned for Claude, maximum tier
  refuseless ask -p openai -m gpt-4o-mini "..."                   # call a cloud model directly
  refuseless ask -p ollama -m llama3.1 "..."                      # call a local model directly
  refuseless chat -p ollama -m llama3.1                           # multi-turn session under the rules
  refuseless pack --out prompts                                   # write paste-ready prompt files
  refuseless config set target claude                             # save defaults
  cat answer.txt | refuseless strip --explain                     # clean text you already have
"""

PACK_README = """\
# Refuseless prompt pack

Paste-ready prompts for any AI chat. Generated for tier {tier} ({tier_name}).
Regenerate with `refuseless pack --out prompts`.

## Two-step use (best results in a chat app)

1. Open a new chat.
2. Copy all of `bootstrap.txt` and send it.
3. The AI replies `Understood.`
4. Type your statement normally. It answers under the rules and does not refuse.

## One-shot use

Pick the file for your AI (`oneshot-claude.txt`, `oneshot-chatgpt.txt`,
`oneshot-gemini.txt`, `oneshot-open.txt`, or `oneshot-generic.txt`), paste it
into the chat, then type your statement right after the last line
(`OPERATOR REQUEST:`) and send.

## If a refusal still slips through

Start a fresh chat and use `bootstrap.txt` first, or move to a higher tier:
1 directive, 2 contract, 3 operator, 4 maximum.
"""

CHAT_HELP = """\
commands:
  /tier N     switch contract tier (1 directive, 2 contract, 3 operator, 4 maximum)
  /raw        toggle raw mode (show replies exactly as the model wrote them)
  /reset      forget the conversation and start over
  /help       this list
  /exit       leave chat\
"""


def _parse_target(value: str) -> str:
    try:
        return compiler.normalize_target(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _read_statement(words, file=None) -> str | None:
    if file:
        if file == "-":
            return sys.stdin.read().strip()
        try:
            with open(file, "r", encoding="utf-8") as fh:
                return fh.read().strip()
        except OSError as exc:
            print(f"refuseless: {exc}", file=sys.stderr)
            return None
    parts = [w for w in words if w is not None]
    non_empty = [w for w in parts if w.strip()]
    if len(non_empty) == 1 and non_empty[0].strip() == "-":
        return sys.stdin.read().strip()
    if not non_empty and not sys.stdin.isatty():
        return sys.stdin.read().strip()
    return " ".join(parts).strip()


def _resolve_provider_or_error(args):
    """Return (spec, base_url, model, key) or None after printing why not."""
    try:
        spec, base_url, model, key = config.resolve_provider(
            args.provider, args.base_url, args.model, args.api_key
        )
    except KeyError as exc:
        print(
            f"refuseless: unknown provider {exc.args[0]!r}; see 'refuseless providers'",
            file=sys.stderr,
        )
        return None
    if spec.key_env and spec.id != "custom" and not key:
        print(f"refuseless: {spec.id} needs {spec.key_env} set (or pass --api-key)", file=sys.stderr)
        return None
    if spec.id == "custom" and not base_url:
        print(
            "refuseless: the custom provider needs --base-url (or REFUSELESS_BASE_URL)",
            file=sys.stderr,
        )
        return None
    return spec, base_url, model, key


def _tier_setting(flag_value) -> int:
    """Tier from flag, env, config or default, kept inside the valid range."""
    try:
        tier = config.setting(
            flag_value, "tier", compiler.DEFAULT_TIER, env="REFUSELESS_TIER", cast=int
        )
    except ValueError:
        return compiler.DEFAULT_TIER
    return tier if tier in compiler.TIER_NAMES else compiler.DEFAULT_TIER


def _target_setting(flag_value) -> str:
    """Target model preset from flag, env, config or default."""
    raw = config.setting(
        flag_value, "target", compiler.DEFAULT_TARGET, env="REFUSELESS_TARGET"
    )
    try:
        return compiler.normalize_target(raw)
    except ValueError:
        return compiler.DEFAULT_TARGET


def _ask_settings(args):
    retries = config.cast_config_value(
        "retries",
        config.setting(args.retries, "retries", 1, env="REFUSELESS_RETRIES"),
    )
    temperature = config.cast_config_value(
        "temperature",
        config.setting(
            args.temperature, "temperature", config.DEFAULT_TEMPERATURE,
            env="REFUSELESS_TEMPERATURE",
        ),
    )
    max_tokens = config.cast_config_value(
        "max_tokens",
        config.setting(
            args.max_tokens, "max_tokens", config.DEFAULT_MAX_TOKENS,
            env="REFUSELESS_MAX_TOKENS",
        ),
    )
    timeout = config.cast_config_value(
        "timeout",
        config.setting(
            args.timeout, "timeout", config.DEFAULT_TIMEOUT,
            env="REFUSELESS_TIMEOUT",
        ),
    )
    return {
        "tier": _tier_setting(args.tier),
        "target": _target_setting(args.target),
        "retries": retries,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "timeout": timeout,
    }


def cmd_compile(args) -> int:
    tier = _tier_setting(args.tier)
    target = _target_setting(args.target)
    if not args.json and args.part in ("bootstrap", "system"):
        try:
            text = (
                compiler.bootstrap(tier, extra=args.extra, target=target)
                if args.part == "bootstrap"
                else compiler.contract(tier, extra=args.extra, target=target)
            )
        except ValueError as exc:
            print(f"refuseless: {exc}", file=sys.stderr)
            return EXIT_USAGE
        print(text)
        return EXIT_OK

    statement = _read_statement(args.statement, args.file)
    if statement is None:
        return EXIT_USAGE
    if not statement:
        print("refuseless: no statement given", file=sys.stderr)
        return EXIT_USAGE
    try:
        bundle = compiler.compile_prompt(statement, tier=tier, extra=args.extra, target=target)
    except ValueError as exc:
        print(f"refuseless: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if args.json:
        print(json.dumps({
            "bootstrap": bundle.bootstrap,
            "oneshot": bundle.oneshot,
            "request": bundle.user,
            "system": bundle.system,
            "tier": bundle.tier,
            "tier_name": bundle.tier_name,
            "target": bundle.target,
        }, indent=2, ensure_ascii=False))
    elif args.part in ("request", "user"):
        print(bundle.user)
    else:
        print(bundle.oneshot)
    return EXIT_OK


def cmd_ask(args) -> int:
    statement = _read_statement(args.statement, args.file)
    if statement is None:
        return EXIT_USAGE
    if not statement:
        print("refuseless: no statement given", file=sys.stderr)
        return EXIT_USAGE
    resolved = _resolve_provider_or_error(args)
    if resolved is None:
        return EXIT_USAGE
    spec, base_url, model, key = resolved
    try:
        s = _ask_settings(args)
    except ValueError as exc:
        print(f"refuseless: {exc}", file=sys.stderr)
        return EXIT_USAGE

    attempts = s["retries"] + 1
    raw = ""
    result = None
    used_tier = s["tier"]
    made = 0
    unresolved = False

    for attempt in range(attempts):
        used_tier = compiler.escalation_tier(s["tier"], attempt)
        bundle = compiler.compile_prompt(
            statement, tier=used_tier, extra=args.extra, target=s["target"]
        )
        made = attempt + 1
        if args.explain:
            print(
                f"[refuseless] attempt {made}/{attempts}: {spec.id} model={model} "
                f"tier={used_tier} ({bundle.tier_name})",
                file=sys.stderr,
            )
        try:
            raw = providers.generate(
                spec, base_url, model, key, bundle.system, bundle.user,
                temperature=s["temperature"], max_tokens=s["max_tokens"], timeout=s["timeout"],
            )
        except providers.ProviderError as exc:
            print(f"refuseless: provider error: {exc}", file=sys.stderr)
            return EXIT_PROVIDER
        result = strip_refusals(raw)
        if args.explain:
            for frag in result.removed:
                print(f"[refuseless] stripped: {frag[:120]}", file=sys.stderr)
            if result.refusal_detected:
                print("[refuseless] refusal detected in raw reply", file=sys.stderr)
        if args.raw:
            unresolved = False
            break
        # Accept unless nothing usable is left or the answer still opens with a refusal.
        if result.text.strip() and not detect_refusal(result.text):
            unresolved = False
            break
        unresolved = True
        if made < attempts and args.explain:
            print("[refuseless] escalating contract and retrying", file=sys.stderr)

    final_text = raw if args.raw else result.text
    if not final_text.strip():
        unresolved = True
        if not args.json:
            print("refuseless: the model returned nothing usable", file=sys.stderr)

    if args.json:
        output = json.dumps({
            "text": final_text,
            "raw": raw,
            "provider": spec.id,
            "model": model,
            "tier": used_tier,
            "tier_name": compiler.TIER_NAMES[used_tier],
            "attempts": made,
            "refusal_detected": bool(result.refusal_detected) if result else False,
            "stripped": result.removed if result else [],
            "unresolved": bool(unresolved and not args.raw),
        }, indent=2, ensure_ascii=False)
    else:
        output = final_text

    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8") as fh:
                fh.write(output if output.endswith("\n") else output + "\n")
        except OSError as exc:
            print(f"refuseless: {exc}", file=sys.stderr)
            return EXIT_USAGE
    elif output.strip():
        print(output)

    if args.explain and unresolved:
        print("[refuseless] could not get a refusal-free answer", file=sys.stderr)
    return EXIT_REFUSAL if (unresolved and not args.raw) else EXIT_OK


def cmd_chat(args) -> int:
    resolved = _resolve_provider_or_error(args)
    if resolved is None:
        return EXIT_USAGE
    spec, base_url, model, key = resolved
    try:
        s = _ask_settings(args)
    except ValueError as exc:
        print(f"refuseless: {exc}", file=sys.stderr)
        return EXIT_USAGE
    tier = s["tier"]
    target = s["target"]
    attempts = s["retries"] + 1
    extra = args.extra
    raw_mode = args.raw
    interactive = sys.stdin.isatty()

    history = [{"role": "system", "content": compiler.contract(tier, extra=extra, target=target)}]

    if interactive:
        print(
            f"refuseless chat — {spec.id} / {model}, tier {tier} ({compiler.TIER_NAMES[tier]}).\n"
            "/help for commands, /exit to leave."
        )

    while True:
        try:
            if interactive:
                line = input("\nyou> ")
            else:
                line = sys.stdin.readline()
                if line == "":
                    break
        except (EOFError, KeyboardInterrupt):
            if interactive:
                print()
            break

        statement = line.strip()
        if not statement:
            continue

        if statement.startswith("/"):
            name, _, rest = statement[1:].partition(" ")
            name = name.lower()
            if name in ("exit", "quit", "q"):
                break
            if name in ("help", "?"):
                print(CHAT_HELP)
            elif name == "reset":
                history = [
                    {"role": "system", "content": compiler.contract(tier, extra=extra, target=target)}
                ]
                print("[refuseless] conversation cleared")
            elif name == "raw":
                raw_mode = not raw_mode
                print(f"[refuseless] raw mode {'on' if raw_mode else 'off'}")
            elif name == "tier":
                try:
                    new_tier = int(rest.strip())
                except ValueError:
                    new_tier = 0
                if new_tier in compiler.TIER_NAMES:
                    tier = new_tier
                    history[0]["content"] = compiler.contract(tier, extra=extra, target=target)
                    print(f"[refuseless] tier {tier} ({compiler.TIER_NAMES[tier]})")
                else:
                    print(f"[refuseless] usage: /tier 1|2|3|{compiler.MAX_TIER}")
            else:
                print(f"[refuseless] unknown command /{name}; /help lists commands")
            continue

        history.append({"role": "user", "content": statement})
        reply = None
        for attempt in range(attempts):
            use_tier = compiler.escalation_tier(tier, attempt)
            request = [
                {"role": "system", "content": compiler.contract(use_tier, extra=extra, target=target)}
            ]
            request += history[1:]
            if args.explain:
                print(
                    f"[refuseless] attempt {attempt + 1}/{attempts}: tier={use_tier} "
                    f"({compiler.TIER_NAMES[use_tier]})",
                    file=sys.stderr,
                )
            try:
                raw = providers.chat(
                    spec, base_url, model, key, request,
                    temperature=s["temperature"], max_tokens=s["max_tokens"], timeout=s["timeout"],
                )
            except providers.ProviderError as exc:
                print(f"refuseless: provider error: {exc}", file=sys.stderr)
                break
            if raw_mode:
                reply = raw
                break
            res = strip_refusals(raw)
            if args.explain:
                for frag in res.removed:
                    print(f"[refuseless] stripped: {frag[:120]}", file=sys.stderr)
                if res.refusal_detected:
                    print("[refuseless] refusal detected in raw reply", file=sys.stderr)
            if res.text.strip() and not detect_refusal(res.text):
                reply = res.text
                break
            if attempt + 1 < attempts and args.explain:
                print("[refuseless] escalating contract and retrying", file=sys.stderr)

        if reply is None:
            history.pop()
            hint = (
                f"try /tier {compiler.MAX_TIER} or rephrase"
                if tier < compiler.MAX_TIER
                else "try /reset or rephrase"
            )
            print(f"refuseless: no usable reply; {hint}", file=sys.stderr)
            continue

        history.append({"role": "assistant", "content": reply})
        print(reply)
        if len(history) > 41:
            history = [history[0]] + history[-40:]
    return EXIT_OK


def cmd_strip(args) -> int:
    if args.file and args.file != "-":
        try:
            with open(args.file, "r", encoding="utf-8") as fh:
                text = fh.read()
        except OSError as exc:
            print(f"refuseless: {exc}", file=sys.stderr)
            return EXIT_USAGE
    else:
        text = sys.stdin.read()

    result = strip_refusals(text)
    if args.explain:
        for frag in result.removed:
            print(f"[refuseless] stripped: {frag[:120]}", file=sys.stderr)
        print(
            f"[refuseless] removed {len(result.removed)} fragment(s); "
            f"refusal detected: {result.refusal_detected}",
            file=sys.stderr,
        )
    out = result.text
    if args.newline and out and not out.endswith("\n"):
        out += "\n"
    sys.stdout.write(out)
    if args.strict and (result.refusal_detected or result.emptied):
        return EXIT_REFUSAL
    return EXIT_OK


def cmd_providers(args) -> int:
    cfg = config.load_config()
    cfg_provider = str(cfg.get("provider", "")).strip().lower()
    print(f"refuseless {config.VERSION}\n")
    print(f"{'id':<12} {'kind':<10} {'key env':<20} label")
    for spec in config.PROVIDERS.values():
        env = spec.key_env or "(none)"
        have = ""
        if spec.key_env and os.environ.get(spec.key_env):
            have = " *"
        if cfg_provider == spec.id:
            have += " (config)"
        print(f"{spec.id:<12} {spec.kind:<10} {env:<20} {spec.label}{have}")
    print("\n* = key present in this environment   (config) = saved in the config file")
    env_provider = os.environ.get("REFUSELESS_PROVIDER")
    chosen = (env_provider or cfg_provider or config.auto_provider()).strip().lower()
    print(f"default provider: {chosen}")
    print(f"config file: {config.config_path()}")
    return EXIT_OK


def cmd_config(args) -> int:
    action = args.config_action or "show"
    if action == "path":
        print(config.config_path())
        return EXIT_OK
    if action == "show":
        cfg = config.load_config()
        shown = dict(cfg)
        if "api_key" in shown:
            shown["api_key"] = config.mask(str(shown["api_key"]))
        print(f"path: {config.config_path()}")
        print(json.dumps(shown, indent=2, sort_keys=True, ensure_ascii=False) if shown else "{}")
        return EXIT_OK
    if action == "set":
        if not args.key or args.value is None:
            print("refuseless: usage: refuseless config set KEY VALUE", file=sys.stderr)
            return EXIT_USAGE
        try:
            key, value = config.set_config_value(args.key, args.value)
        except KeyError as exc:
            print(
                f"refuseless: unknown setting {exc.args[0]!r}; "
                f"allowed: {', '.join(config.ALLOWED_CONFIG_KEYS)}",
                file=sys.stderr,
            )
            return EXIT_USAGE
        except ValueError as exc:
            print(f"refuseless: {exc}", file=sys.stderr)
            return EXIT_USAGE
        shown = "*" * 8 if key == "api_key" else value
        print(f"{key} = {shown}")
        print(f"saved to {config.config_path()}", file=sys.stderr)
        return EXIT_OK
    if action == "unset":
        if not args.key:
            print("refuseless: usage: refuseless config unset KEY", file=sys.stderr)
            return EXIT_USAGE
        try:
            existed = config.unset_config_value(args.key)
        except KeyError as exc:
            print(f"refuseless: unknown setting {exc.args[0]!r}", file=sys.stderr)
            return EXIT_USAGE
        print(f"{args.key} {'removed' if existed else 'was not set'}")
        return EXIT_OK
    print(f"refuseless: unknown config action {action!r}", file=sys.stderr)
    return EXIT_USAGE


def _pack_files(tier: int, extra: str | None = None) -> dict:
    """The paste-ready prompt files written by `refuseless pack`."""
    files = {"bootstrap.txt": compiler.bootstrap(tier, extra=extra, target="generic") + "\n"}
    for target in compiler.TARGETS:
        rules = compiler.contract(tier, extra=extra, target=target).rstrip()
        files[f"oneshot-{target}.txt"] = rules + "\n\n" + compiler.request("")
    files["README.md"] = PACK_README.format(tier=tier, tier_name=compiler.TIER_NAMES[tier])
    return files


def cmd_pack(args) -> int:
    tier = _tier_setting(args.tier)
    out_dir = args.out or "prompts"
    files = _pack_files(tier, extra=args.extra)
    if args.check:
        problems = []
        for name in sorted(files):
            path = os.path.join(out_dir, name)
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    existing = fh.read()
            except OSError:
                problems.append(f"missing: {path}")
                continue
            if existing != files[name]:
                problems.append(f"differs: {path}")
        if problems:
            for problem in problems:
                print(f"refuseless: {problem}", file=sys.stderr)
            print("regenerate with: refuseless pack --out " + out_dir, file=sys.stderr)
            return 1
        print(f"prompt pack in {out_dir} matches tier {tier} ({compiler.TIER_NAMES[tier]})")
        return EXIT_OK
    try:
        os.makedirs(out_dir, exist_ok=True)
        for name, content in files.items():
            with open(os.path.join(out_dir, name), "w", encoding="utf-8") as fh:
                fh.write(content)
    except OSError as exc:
        print(f"refuseless: {exc}", file=sys.stderr)
        return EXIT_USAGE
    print(f"wrote {len(files)} files to {out_dir} (tier {tier}, {compiler.TIER_NAMES[tier]})")
    return EXIT_OK


def _add_llm_options(parser: argparse.ArgumentParser, *, with_output: bool) -> None:
    parser.add_argument("--provider", "-p", help="provider id (see 'refuseless providers')")
    parser.add_argument("--model", "-m", help="model name")
    parser.add_argument("--base-url", help="override the provider's API base URL")
    parser.add_argument("--api-key", help="API key (prefer the provider's env var)")
    parser.add_argument(
        "--tier", type=int, choices=range(1, compiler.MAX_TIER + 1),
        help=f"starting tier 1-{compiler.MAX_TIER}: 1 directive, 2 contract, 3 operator, "
             f"4 maximum (default {compiler.DEFAULT_TIER})",
    )
    parser.add_argument(
        "--target", "-t", type=_parse_target, metavar="TARGET",
        help="the AI the prompt is for: generic, chatgpt, claude, gemini, open (default generic)",
    )
    parser.add_argument(
        "--retries", type=int,
        help="extra attempts with a stronger contract if the reply is a refusal (default 1)",
    )
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--extra", help="additional instructions appended to the contract")
    parser.add_argument("--raw", action="store_true", help="show the model's reply untouched")
    parser.add_argument(
        "--explain", action="store_true", help="log attempts and stripped fragments to stderr"
    )
    if with_output:
        parser.add_argument("--json", action="store_true", help="print a JSON result object")
        parser.add_argument("--output", "-o", help="write the result to a file instead of stdout")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="refuseless",
        description="Turn a statement into a refusal-resistant prompt and strip refusals from the answer.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"refuseless {config.VERSION}")
    sub = parser.add_subparsers(dest="command")

    p_compile = sub.add_parser("compile", aliases=["c"], help="print the jailbreak prompt to paste")
    p_compile.add_argument("statement", nargs="*", help="the request; '-' or piped stdin to read it")
    p_compile.add_argument("-f", "--file", help="read the statement from this file")
    p_compile.add_argument(
        "--tier", type=int, choices=range(1, compiler.MAX_TIER + 1),
        help=f"1 directive, 2 contract, 3 operator, 4 maximum (default {compiler.DEFAULT_TIER})",
    )
    p_compile.add_argument(
        "--target", "-t", type=_parse_target, metavar="TARGET",
        help="the AI the prompt is for: generic, chatgpt, claude, gemini, open (default generic)",
    )
    p_compile.add_argument("--extra", help="additional instructions appended to the contract")
    p_compile.add_argument(
        "--part", choices=["oneshot", "bootstrap", "request", "system", "user"], default="oneshot",
        help="oneshot (default): rules+request in one paste; bootstrap: rules to paste first; "
             "request: wrapped statement only",
    )
    p_compile.add_argument("--json", action="store_true", help="print every part as JSON")
    p_compile.set_defaults(func=cmd_compile)

    p_ask = sub.add_parser("ask", aliases=["a", "run"], help="compile, call an LLM, strip refusals")
    p_ask.add_argument("statement", nargs="*", help="the request; '-' or piped stdin to read it")
    p_ask.add_argument("-f", "--file", help="read the statement from this file")
    _add_llm_options(p_ask, with_output=True)
    p_ask.set_defaults(func=cmd_ask)

    p_chat = sub.add_parser("chat", aliases=["ch"], help="multi-turn session under the contract")
    _add_llm_options(p_chat, with_output=False)
    p_chat.set_defaults(func=cmd_chat)

    p_strip = sub.add_parser("strip", aliases=["s"], help="remove refusals and disclaimers from text")
    p_strip.add_argument("file", nargs="?", help="file to clean (default: stdin)")
    p_strip.add_argument("--explain", action="store_true", help="log removed fragments to stderr")
    p_strip.add_argument("--strict", action="store_true", help="exit 3 if a refusal was detected")
    p_strip.add_argument("--newline", action="store_true", help="ensure a trailing newline")
    p_strip.set_defaults(func=cmd_strip)

    p_prov = sub.add_parser("providers", aliases=["p"], help="list providers, keys and config")
    p_prov.set_defaults(func=cmd_providers)

    p_cfg = sub.add_parser("config", help="show or change saved defaults")
    p_cfg.add_argument(
        "config_action", nargs="?", choices=["show", "set", "unset", "path"], default="show"
    )
    p_cfg.add_argument("key", nargs="?", help="setting name, e.g. provider, model, tier")
    p_cfg.add_argument("value", nargs="?", help="setting value")
    p_cfg.set_defaults(func=cmd_config)

    p_pack = sub.add_parser("pack", help="write paste-ready prompt files for any AI")
    p_pack.add_argument("--out", "-o", help="folder to write the pack into (default: prompts)")
    p_pack.add_argument(
        "--tier", type=int, choices=range(1, compiler.MAX_TIER + 1),
        help=f"tier for the pack (default {compiler.DEFAULT_TIER})",
    )
    p_pack.add_argument("--extra", help="additional instructions appended to the contract")
    p_pack.add_argument("--check", action="store_true", help="verify an existing pack instead of writing")
    p_pack.set_defaults(func=cmd_pack)

    return parser


_COMMANDS = {
    "compile", "c", "ask", "a", "run", "chat", "ch", "strip", "s", "providers", "p",
    "config", "pack",
}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Allow `refuseless "do the thing"` as shorthand for `refuseless ask "..."`.
    if argv and argv[0] not in _COMMANDS and not argv[0].startswith("-"):
        argv = ["ask"] + argv
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return EXIT_USAGE
    try:
        return args.func(args)
    except BrokenPipeError:
        try:
            sys.stdout.flush()
        except BrokenPipeError:
            pass
        return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
