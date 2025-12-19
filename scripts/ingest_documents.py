#!/usr/bin/env python3
"""Data ingestion pipeline for indexing PDF documents into Qdrant.

This script provides a CLI for ingesting PDF documents into the vector database.
Documents are processed, chunked, embedded, and stored in Qdrant for RAG queries.

Usage:
    # Ingest a single PDF
    python -m scripts.ingest_documents --file docs/weather_guide.pdf

    # Ingest all PDFs in a directory
    python -m scripts.ingest_documents --directory data/documents/

    # List all indexed documents
    python -m scripts.ingest_documents --list

    # Clear all documents (use with caution)
    python -m scripts.ingest_documents --clear
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.services.document_processor import DocumentProcessor
from src.services.vector_store import VectorStoreService


class DocumentIngestionPipeline:
    """Pipeline for ingesting documents into Qdrant vector database."""

    def __init__(self) -> None:
        """Initialize the ingestion pipeline."""
        self._processor = DocumentProcessor()
        self._vector_store = VectorStoreService()

    def ingest_file(self, file_path: str | Path) -> dict:
        """Ingest a single PDF file into Qdrant.

        Args:
            file_path: Path to the PDF file

        Returns:
            dict with ingestion result including document_id, chunks count, etc.
        """
        file_path = Path(file_path)

        if not file_path.exists():
            return {"status": "error", "message": f"File not found: {file_path}"}

        if file_path.suffix.lower() != ".pdf":
            return {"status": "error", "message": f"Not a PDF file: {file_path}"}

        print(f"Processing: {file_path.name}")

        try:
            result = self._processor.process_from_path(str(file_path))
            print(f"Indexed: {result.get('filename', file_path.name)}")
            print(f"- Document ID: {result.get('document_id', 'N/A')}")
            print(f"- Pages: {result.get('pages', 'N/A')}")
            print(f"- Chunks: {result.get('chunks', 'N/A')}")
            print(f"- Status: {result.get('status', 'N/A')}")
            return result
        except Exception as e:
            error_msg = f"Failed to process {file_path.name}: {str(e)}"
            print(f"{error_msg}")
            return {"status": "error", "message": error_msg}

    def ingest_directory(self, directory_path: str | Path) -> list[dict]:
        """Ingest all PDF files in a directory.

        Args:
            directory_path: Path to directory containing PDF files

        Returns:
            List of ingestion results for each file
        """
        directory_path = Path(directory_path)

        if not directory_path.exists():
            print(f"Directory not found: {directory_path}")
            return []

        if not directory_path.is_dir():
            print(f"Not a directory: {directory_path}")
            return []

        pdf_files = list(directory_path.glob("**/*.pdf"))

        if not pdf_files:
            print(f"⚠️  No PDF files found in {directory_path}")
            return []

        print(f"Found {len(pdf_files)} PDF file(s) in {directory_path}")
        print("-" * 50)

        results = []
        for pdf_file in pdf_files:
            result = self.ingest_file(pdf_file)
            results.append(result)
            print()

        # Summary
        successful = sum(1 for r in results if r.get("status") != "error")
        failed = len(results) - successful

        print("-" * 50)
        print(f"Summary: {successful} successful, {failed} failed")

        return results

    def list_documents(self) -> list[dict]:
        """List all indexed documents in Qdrant.

        Returns:
            List of document metadata
        """
        print("Indexed Documents:")
        print("-" * 50)

        try:
            documents = self._vector_store.list_documents()

            if not documents:
                print("   No documents indexed yet.")
                return []

            for i, doc in enumerate(documents, 1):
                print(f"{i}. {doc.get('name', 'Unknown')}")
                print(f"   - Chunks: {doc.get('chunk_count', 'N/A')}")
                print(f"   - Uploaded: {doc.get('uploaded_at', 'N/A')}")
                print()

            print(f"Total: {len(documents)} document(s)")
            return documents

        except Exception as e:
            print(f"Error listing documents: {str(e)}")
            return []

    def clear_all(self, confirm: bool = False) -> bool:
        """Clear all documents from Qdrant.

        Args:
            confirm: Must be True to actually clear

        Returns:
            True if cleared successfully
        """
        if not confirm:
            print("⚠️  Use --confirm flag to actually clear all documents")
            return False

        print("Clearing all indexed documents...")

        try:
            self._vector_store.delete_all()
            print("All documents cleared successfully")
            return True
        except Exception as e:
            print(f"Error clearing documents: {str(e)}")
            return False


def main():
    """Main entry point for the ingestion CLI."""
    parser = argparse.ArgumentParser(
        description="Document ingestion pipeline for Qdrant vector database",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
        Examples:
        # Ingest a single PDF
        python -m scripts.ingest_documents --file docs/weather_guide.pdf

        # Ingest all PDFs in a directory
        python -m scripts.ingest_documents --directory data/documents/

        # List indexed documents
        python -m scripts.ingest_documents --list

        # Clear all documents
        python -m scripts.ingest_documents --clear --confirm
        """,
    )

    parser.add_argument(
        "--file", "-f",
        type=str,
        help="Path to a single PDF file to ingest",
    )
    parser.add_argument(
        "--directory", "-d",
        type=str,
        help="Path to directory containing PDF files to ingest",
    )
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="List all indexed documents",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear all indexed documents (requires --confirm)",
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Confirm destructive operations",
    )

    args = parser.parse_args()

    # Check that at least one action is specified
    if not any([args.file, args.directory, args.list, args.clear]):
        parser.print_help()
        return 1

    pipeline = DocumentIngestionPipeline()

    if args.list:
        pipeline.list_documents()
        return 0

    if args.clear:
        success = pipeline.clear_all(confirm=args.confirm)
        return 0 if success else 1

    if args.file:
        result = pipeline.ingest_file(args.file)
        return 0 if result.get("status") != "error" else 1

    if args.directory:
        results = pipeline.ingest_directory(args.directory)
        failed = sum(1 for r in results if r.get("status") == "error")
        return 1 if failed > 0 else 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
