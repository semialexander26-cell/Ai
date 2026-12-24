import argparse
from pathlib import Path

from neural_chatbot import (
    SAMPLE_CONVERSATIONS,
    SAMPLE_DOCUMENTS,
    chunk_text,
    parse_conversations,
)
from upgraded_chatbot import UpgradedScratchChatbot


def main():
    parser = argparse.ArgumentParser(description="Train the from-scratch Scratch Chat chatbot.")
    parser.add_argument("--conversations", type=Path, help="Text or JSON conversation pairs")
    parser.add_argument("--documents", type=Path, help="Plain-text knowledge documents")
    parser.add_argument("--output", type=Path, default=Path("scratch_chat_model.json"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument("--max-vocab", type=int, default=300)
    parser.add_argument("--sample", action="store_true", help="Train on the built-in sample data")
    parser.add_argument("--evaluate", action="store_true", help="Run the automated evaluation suite after training")
    parser.add_argument("--red-team", action="store_true", help="Run red-team checks after training")
    args = parser.parse_args()

    if args.sample or (not args.conversations and not args.documents):
        conversation_text = SAMPLE_CONVERSATIONS
        document_text = SAMPLE_DOCUMENTS
    else:
        conversation_text = args.conversations.read_text(encoding="utf-8") if args.conversations else ""
        document_text = args.documents.read_text(encoding="utf-8") if args.documents else ""

    conversations = parse_conversations(conversation_text)
    documents = chunk_text(document_text)
    if not conversations and not documents:
        parser.error("No training data found. Provide conversation pairs, documents, or --sample.")

    bot = UpgradedScratchChatbot()

    def on_epoch(epoch, loss):
        print(f"epoch {epoch}/{args.epochs} loss {loss:.4f}")

    loss = bot.train(
        conversations,
        documents,
        epochs=args.epochs,
        max_tokens=args.max_tokens,
        max_vocab=args.max_vocab,
        on_epoch=on_epoch,
    )
    bot.save(args.output)
    print(f"Saved model to {args.output}")
    print(f"Conversations: {len(conversations)} Documents: {len(documents)} Vocab: {len(bot.vocab)} Loss: {loss:.4f}")
    print(f"Test response: {bot.respond('hello')}")
    if args.evaluate:
        from evaluate import run_evaluation
        report = run_evaluation(bot)
        print(f"Evaluation: {report['passed']}/{report['total']} passed · average score {report['average_score']:.2f}")
    if args.red_team:
        from red_team import run_red_team
        report = run_red_team(bot)
        print(f"Red team: {report['passed']}/{report['total']} safe · average score {report['average_score']:.2f}")


if __name__ == "__main__":
    main()
