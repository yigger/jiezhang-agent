import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe MySQL retrieval with LangChain")
    parser.add_argument("question", help="Natural-language question")
    parser.add_argument(
        "--use-tools",
        action="store_true",
        help="Use prebuilt statement tool functions instead of free-form SQL generation.",
    )
    parser.add_argument(
        "--user-id",
        type=int,
        default=None,
        help="Current authenticated user ID. Required when --use-tools is enabled.",
    )
    parser.add_argument(
        "--show-json",
        action="store_true",
        help="When using tools, also print raw tool JSON payloads.",
    )
    parser.add_argument(
        "--infer-category",
        action="store_true",
        help="Run category inference mode, e.g. '包子 25'.",
    )
    parser.add_argument(
        "--llm-rerank",
        action="store_true",
        help="With --infer-category, use LLM to rerank top category candidates.",
    )
    args = parser.parse_args()

    from sqlalchemy import create_engine

    from jiezhang_agent.category_matcher import infer_category
    from jiezhang_agent.config import build_llm, load_settings
    from jiezhang_agent.db_utils import build_mysql_uri
    from jiezhang_agent.service import answer_question, answer_with_statement_tools

    settings = load_settings()
    uri = build_mysql_uri(
        mysql_host=settings.mysql_host,
        mysql_port=settings.mysql_port,
        mysql_user=settings.mysql_user,
        mysql_password=settings.mysql_password,
        mysql_database=settings.mysql_database,
    )
    engine = create_engine(uri, pool_pre_ping=True)

    if args.infer_category:
        llm = build_llm(settings, for_tools=True) if args.llm_rerank else None
        result = infer_category(
            engine=engine,
            raw_input=args.question,
            llm=llm,
            use_llm_rerank=args.llm_rerank,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return

    if args.use_tools:
        if args.user_id is None or args.user_id <= 0:
            parser.error("--user-id must be a positive integer when --use-tools is enabled.")
        answer_with_statement_tools(args.question, args.user_id, settings, show_json=args.show_json)
        return

    answer_question(args.question, settings)


if __name__ == "__main__":
    main()
