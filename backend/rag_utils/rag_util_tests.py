from pathlib import Path
import importlib.util
import sys
from node_extract import *
from ragmodel import RagBlock
from parsedoc import *
from rag_embeds import embed_blocks, store_vals
from vector_db import db_connection


"""
Demo / test runner for your Markdown -> RagBlock pipeline.

What this tests:
1. Finds your parser module automatically.
2. Tests extractType().
3. Builds a Markdown tree from testdoc.md.
4. Prints the top-level Markdown nodes.
5. Runs node_parse() on each node.
6. Runs mdblocks().
7. Prints the RagBlocks that would later be embedded for RAG.
"""


# Repo-relative; the demo docs live in the repo-level data/ dir. Run this
# script from the repo root (or adjust the path).
TEST_MD_FILE = "data/corpus/testdoc.md"


def find_parser_module():
    """
    Automatically find the .py file that contains your parser functions.

    This avoids needing to rename your existing file or change your structure.
    """
    current_file = Path(__file__).name

    candidates = []

    # Search next to this file (not the cwd) so the script works when run
    # from the repo root, where TEST_MD_FILE resolves.
    for path in Path(__file__).parent.glob("*.py"):
        if path.name in {current_file, "ragmodel.py"}:
            continue

        text = path.read_text(encoding="utf-8")

        required_functions = [
            "def node_parse",
            "def node_line",
            "def block_id",
            "def heading_level",
            "def build_heading_path",
            "def mdblocks",
            "def treeBuilder",
            "def extractType",
        ]

        if all(fn in text for fn in required_functions):
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(
            "Could not find a parser .py file containing all required functions."
        )

    if len(candidates) > 1:
        print("Multiple possible parser files found:")
        for c in candidates:
            print(f"  - {c}")
        print(f"\nUsing: {candidates[0]}\n")

    module_path = candidates[0]
    module_name = module_path.stem

    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)

    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


def preview_text(text, max_len=120):
    """
    Make long text easier to print in the terminal.
    """
    text = text.replace("\n", "\\n")

    if len(text) > max_len:
        return text[:max_len] + "..."

    return text


def ragblock_to_embedding_text(block):
    """
    This is not changing your RagBlock.

    This just demonstrates what you might feed into an embedding model later.
    It includes the heading path so the block has more context.
    """
    heading = " > ".join(block.heading_path)

    if heading:
        return f"{heading}\n\n{block.text}"

    return block.text


def test_extract_type(parser):
    print("\n=== Testing extractType() ===")

    examples = [
        "testdoc.md",
        "README.MD",
        "notes.txt",
        "archive.tar.gz",
        "no_extension",
    ]

    for filename in examples:
        result = parser.extractType(filename)
        print(f"extractType({filename!r}) -> {result!r}")

    assert parser.extractType("testdoc.md") == "md"
    assert parser.extractType("README.MD") == "md"
    assert parser.extractType("notes.txt") == "txt"

    print("extractType() tests passed.")


def test_tree_builder(parser):
    print("\n=== Testing treeBuilder() ===")

    md_path = Path(TEST_MD_FILE)

    if not md_path.exists():
        raise FileNotFoundError(
            f"Could not find {TEST_MD_FILE}. Put this demo file next to your dummy markdown file."
        )

    tree = parser.treeBuilder(TEST_MD_FILE)

    print(f"Tree type: {type(tree)}")
    print(f"Number of top-level children: {len(tree.children)}")

    assert tree is not None
    assert hasattr(tree, "children")
    assert len(tree.children) > 0

    print("treeBuilder() test passed.")

    return tree


def demo_top_level_nodes(parser, tree):
    print("\n=== Top-level Markdown nodes ===")

    for i, child in enumerate(tree.children):
        line_start, line_end = parser.node_line(child)

        print(
            f"[{i}] type={child.type!r}, "
            f"lines=({line_start}, {line_end}), "
            f"markup={getattr(child, 'markup', None)!r}"
        )


def demo_node_parse(parser, tree):
    print("\n=== Testing node_parse() on top-level nodes ===")

    for i, child in enumerate(tree.children):
        parsed = parser.node_parse(child)

        print(f"\nNode [{i}]")
        print(f"  type: {child.type}")
        print(f"  parsed text: {preview_text(parsed)!r}")

        # node_parse may return None for unsupported node types.
        # That is okay for now, but useful to see.
        if parsed is None:
            print("  WARNING: node_parse() returned None for this node type.")


def test_heading_helpers(parser):
    print("\n=== Testing heading path helpers ===")

    path = []

    path = parser.build_heading_path(path, 1, "Main Title")
    print(f"After H1: {path}")
    assert path == ["Main Title"]

    path = parser.build_heading_path(path, 2, "Install")
    print(f"After H2: {path}")
    assert path == ["Main Title", "Install"]

    path = parser.build_heading_path(path, 3, "Linux")
    print(f"After H3: {path}")
    assert path == ["Main Title", "Install", "Linux"]

    path = parser.build_heading_path(path, 2, "Usage")
    print(f"After new H2: {path}")
    assert path == ["Main Title", "Usage"]

    print("Heading helper tests passed.")


def test_mdblocks(parser, tree):
    print("\n=== Testing mdblocks() ===")

    blocks = parser.mdblocks(tree, TEST_MD_FILE)

    print(f"Number of RagBlocks created: {len(blocks)}")

    assert isinstance(blocks, list)
    assert len(blocks) > 0

    for block in blocks:
        assert block.id
        assert block.source_path == TEST_MD_FILE
        assert block.block_type
        assert block.text
        assert isinstance(block.heading_path, list)
        assert "order" in block.metadata
        assert "line_start" in block.metadata
        assert "line_end" in block.metadata

    print("mdblocks() basic tests passed.")

    print("\n--- RagBlock output preview ---")

    for block in blocks:
        print("\n------------------------------")
        print(f"id: {block.id}")
        print(f"source_path: {block.source_path}")
        print(f"block_type: {block.block_type}")
        print(f"heading_path: {block.heading_path}")
        print(f"metadata: {block.metadata}")
        print(f"text: {preview_text(block.text)}")

    return blocks


def demo_embedding_text(blocks):
    print("\n=== Demo: text you may later feed into an embedding model ===")

    for block in blocks:
        embedding_text = ragblock_to_embedding_text(block)

        print("\n------------------------------")
        print(f"block id: {block.id}")
        print(preview_text(embedding_text, max_len=250))


def test_parse_embed_and_store():
    """
    Full end-to-end pipeline test:
    1. Parse testdoc.md into RagBlocks (handleMarkdown).
    2. Embed the blocks (embed_blocks).
    3. Store the embeddings in the Chroma collection (store_vals).
    4. Read back and print every document stored in the collection.
    """
    print("\n=== Testing parse -> embed -> store -> read back ===")

    # 1. Parse the markdown file into RagBlocks.
    blocks = handleMarkdown(TEST_MD_FILE)
    print(f"Parsed {len(blocks)} blocks from {TEST_MD_FILE}")

    # 2. Turn each block into an embedding vector.
    values, embeds = embed_blocks(blocks)
    print(f"Generated {len(embeds)} embeddings")

    # 3. Connect to the vector DB and store the embedded blocks.
    client, collection = db_connection()
    store_vals(values, embeds, collection)
    print("Stored embeddings in the collection")

    # 4. Read every document back out of the collection and print it.
    print("\n--- All documents in the collection ---")
    stored = collection.get()
    for i, doc_id in enumerate(stored["ids"]):
        print("\n------------------------------")
        print(f"id: {doc_id}")
        print(f"document: {preview_text(stored['documents'][i])}")
        print(f"metadata: {stored['metadatas'][i]}")

    print(f"\nTotal documents in collection: {len(stored['ids'])}")


def main():
    print("=== RAG Markdown Block Demo Tests ===")

    # All parser functions are already imported at the top of this file
    # (from node_extract import * / from parsedoc import *), so use this
    # module itself as the "parser".
    parser = sys.modules[__name__]

    print(f"Loaded parser module: {parser.__name__}")

    test_extract_type(parser)

    tree = test_tree_builder(parser)

    demo_top_level_nodes(parser, tree)

    demo_node_parse(parser, tree)

    test_heading_helpers(parser)

    blocks = test_mdblocks(parser, tree)

    demo_embedding_text(blocks)

    test_parse_embed_and_store()

    print("\n=== All demo tests completed successfully. ===")


if __name__ == "__main__":
    main()