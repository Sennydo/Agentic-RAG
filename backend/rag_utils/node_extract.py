from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode

# Relative import when loaded as the rag_utils package; flat when run as a
# script from inside rag_utils/.
try:
    from .ragmodel import RagBlock
except ImportError:
    from ragmodel import RagBlock


# ---------------------------------------------------------------------------
# Node / text helpers
# ---------------------------------------------------------------------------

"""
handle various node types and turn them into strings
"""
# Recursively flatten a syntax tree node into plain text, rendering each
# Markdown construct (headings, paragraphs, lists, blockquotes, ...) back into
# a readable string. Always returns a string, never None.
def node_parse(node: SyntaxTreeNode) -> str:

    if node.type in {"text", "code_inline", "html_inline"}:
        return node.content

    if node.type in {"heading", "paragraph", "inline"}:
        res = []
        for child in node.children:
            res.append(node_parse(child))

        text = "".join(res)
        return text.strip()

    if node.type == "bullet_list":
        items = []
        for child in node.children:
            if child.type == "list_item":
                txt = node_parse(child).strip()
                if txt:
                    items.append(f"- {txt}")

        res = "\n".join(items)
        return res

    if node.type == "ordered_list":
        items = []
        id = 1
        for child in node.children:
            if child.type == "list_item":
                txt = node_parse(child).strip()
                if txt:
                    items.append(f"{id}. {txt}")
                    id += 1

        return "\n".join(items)

    if node.type == "blockquote":
        parts = []

        for child in node.children or []:
            txt = node_parse(child).strip()
            if txt:
                parts.append(txt)

        txt = "\n".join(parts)
        quoted = []
        for line in txt.splitlines():
            l = f"> {line}"
            quoted.append(l)

        res = "\n".join(quoted)
        return res

    # Fallback: recurse into children (e.g. list_item) or return raw content.
    # This ensures we always return a string, never None.
    if node.children:
        return "".join(node_parse(child) for child in node.children).strip()

    return node.content or ""


"""
Handles markdown line numbers
"""
# Return the (start, end) source line numbers for a node (1-based start),
# or (None, None) when the node has no source mapping.
def node_line(node) -> tuple[int | None, int | None]:
    if node.map is None:
        return None, None

    start, end = node.map
    return start + 1, end


# ---------------------------------------------------------------------------
# Heading-path helpers
# ---------------------------------------------------------------------------

# Determine a heading's depth from its markup: "#" -> 1, "##" -> 2, etc.
def heading_level(node):
    markup = getattr(node, "markup", "") or ""

    if markup.startswith("#"):
        return len(markup)
    return 1


#Add more levels on top of existing levels
# Update the running heading breadcrumb: keep parent levels above `level`
# and append the current heading text as the new deepest entry.
def build_heading_path(heading_path, level, text):
    new_path = heading_path[:level-1]
    new_path.append(text)
    return new_path


# ---------------------------------------------------------------------------
# Block id helper
# ---------------------------------------------------------------------------

"""
"""
# Build a stable, human-readable id for a block from its source path and index.
def block_id(path, index):
    return f"{path}: id - {index}"


# ---------------------------------------------------------------------------
# Block builder (orchestrator)
# ---------------------------------------------------------------------------

# Walk the top-level nodes of a parsed tree and produce RagBlocks: headings
# update the running heading path (and are skipped), every other non-empty
# node becomes a RagBlock tagged with its id, type, heading path and line span.
def mdblocks(tree, source_path):

    blocks = []
    heading_path = []
    idx = 0

    for child in tree:

        text = node_parse(child)
        line_start, line_end = node_line(child)

        if child.type == "heading":
            level = heading_level(child)
            heading_path = build_heading_path(heading_path, level, text)
            continue

        if not text:
            continue

        ragBlock = RagBlock(
            id = block_id(source_path, idx),
            source_path=source_path,
            block_type=child.type,
            text=text,
            heading_path= heading_path.copy(),
            metadata = {
                "order": idx,
                "line_start": line_start,
                "line_end": line_end,
            }
        )
        blocks.append(ragBlock)
        idx += 1

    return blocks


# ---------------------------------------------------------------------------
# Storage serializer
# ---------------------------------------------------------------------------

# Flatten a RagBlock into a plain dict ready for storage/embedding, computing
# the embedding text (heading-prefixed) alongside the block's metadata.
def block_store(node: RagBlock):
    # Imported lazily to avoid a circular import: parsedoc imports node_extract,
    # so node_extract must not import parsedoc at module load time.
    try:
        from .parsedoc import blockToEmbeddingText
    except ImportError:
        from parsedoc import blockToEmbeddingText

    return {
        "id": node.id,
        "source_path": node.source_path,
        "block_type": node.block_type,
        "embedding_text": blockToEmbeddingText(node),
        "heading_path": node.heading_path,
        "metadata": node.metadata
    }
