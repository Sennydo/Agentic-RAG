import pydantic
from pathlib import Path
import os

from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode

# Relative imports when loaded as the rag_utils package (e.g. from the API);
# flat imports when run as a script from inside rag_utils/.
try:
    from .ragmodel import RagBlock
    from .node_extract import *
except ImportError:
    from ragmodel import RagBlock
    from node_extract import *

"""
Higher level goals:

Parse documentation:

Approach:
    Use Tree to structure data.
"""


# Pipeline entry point: given a file path, detect its type, build a syntax
# tree (for Markdown), turn that tree into RagBlocks, and return them.
def handleMarkdown(filename):
    print("hello")
    fileType = extractType(filename)
    print(f"file type is {fileType}")

    tree = None
    if fileType == "md":
        tree = treeBuilder(filename)

    blocks = mdblocks(tree, filename)
    return blocks


# Detect the file type from its extension: return the lowercase suffix
# without the leading dot (e.g. "md", "txt", "py").
def extractType(fileName):
    # The extension without the leading dot, e.g. "md", "txt", "py".
    fileType = Path(fileName).suffix.lstrip(".").lower()

    if fileType == "md":
        return "md"
    return fileType


# Read a Markdown file and parse it into a nested syntax tree (AST):
# the flat token stream from markdown-it is wrapped into a SyntaxTreeNode.
def treeBuilder(file):
    md = MarkdownIt()

    text = Path(file).read_text(encoding="utf-8")

    # Parse markdown into a flat token stream, then nest it into an AST.
    tokens = md.parse(text)
    tree = SyntaxTreeNode(tokens)

    return tree


# Build the string that will actually be embedded: prefix the block's text
# with its heading path so the embedding carries surrounding document context.
def blockToEmbeddingText(node: RagBlock) -> str:

    if not node.heading_path:
        return node.text
    
    heading = " > ".join(node.heading_path)
    return f"{heading}\n\n{node.text}"


# Persist blocks to disk as JSON Lines (one RagBlock JSON object per line).
def saveBlocksToJsonLine(blocks: list[RagBlock], output_path: str):

    with open(output_path, "w", encoding="utf-8") as f:
        for block in blocks:
            f.write(block.model_dump_json()+ "\n")

    print("Blocks saved to JSON")



if __name__ == "__main__":
    # Demo corpus lives in the repo-level data/ dir (repo root = parents[2]).
    os.chdir(Path(__file__).resolve().parents[2])
    print("hello")
    print(os.getcwd())

    handleMarkdown("data/corpus/testdoc.md")
