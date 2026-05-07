import argparse

from core import InferEngine


def parse_args():
    parser = argparse.ArgumentParser(description="InferEngine CLI")

    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="Path or name of the model",
    )

    parser.add_argument(
        "--attn_type",
        type=str,
        default="minference",
        help="Attention type",
    )

    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=20480,
        help="Maximum number of new tokens",
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default="介绍一下你自己！",
        help="Input prompt",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    engine = InferEngine(
        model_name=args.model_name,
        attn_type=args.attn_type,
    )

    output = engine.chat(
        args.prompt,
        max_new_tokens=args.max_new_tokens,
    )

    print(output)