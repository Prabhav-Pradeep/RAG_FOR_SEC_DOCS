from tokenizers import Tokenizer

# Tables are measured with the EMBEDDING model's tokenizer, because its 512-token
# limit is what silently truncates long chunks. 450 leaves room for the query when
# the cross-encoder reranker reads (query + chunk) together.
# (`tokenizers` is the lightweight library underneath transformers: same counts, loads in <1s.)
_bge_tokenizer = Tokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
TABLE_MAX_TOKENS = 450


def count_tokens(text: str) -> int:
    return len(_bge_tokenizer.encode(text, add_special_tokens=False).ids)


def build_table_header(metadata: dict, caption: str) -> str:
    """
    One line of context put on top of EVERY piece of a table, so a piece from the
    middle still says which filing and which table it belongs to:
    'AAPL 10-Q, period ended 2026-06-27 | Part I, Item 1 | CONDENSED CONSOLIDATED STATEMENTS OF OPERATIONS ...'
    """
    parts = [
        f"{metadata.get('ticker', '')} {metadata.get('form', '')}, period ended {metadata.get('period', '')}",
        metadata.get("section", ""),
        caption,
    ]
    return " | ".join(p for p in parts if p)


def split_table_lines(header: str, lines: list, max_tokens: int = TABLE_MAX_TOKENS) -> list:
    """
    Greedy packing: fill a piece with lines until the next line would push it over
    max_tokens, then start a new piece. EVERY piece starts with the header.

    header = 'AAPL 10-Q ... | CONDENSED CONSOLIDATED STATEMENTS OF OPERATIONS ...'
    lines  = ['Net sales: Products: ...', 'Net sales: Services: ...', ...]
        -> ['<header>\\nline1\\nline2\\n...', '<header>\\nline9\\nline10\\n...', ...]

    A single line that is longer than max_tokens on its own just gets a piece to itself.
    """
    pieces = []          # finished pieces, each a list of lines
    current = []         # lines in the piece being built right now
    current_tokens = count_tokens(header)

    for line in lines:
        line_tokens = count_tokens(line)
        if current and current_tokens+line_tokens>max_tokens:
            pieces.append(current)
            current = []
            current_tokens = count_tokens(header)
        current_tokens+=line_tokens
        current.append(line)
        

    # The last piece is still in `current` after the loop
    if current:
        pieces.append(current)

    return [header + "\n" + "\n".join(piece) for piece in pieces]

def hybrid_chunker(parsed_blocks: list, chunk_size: int = 400, chunk_overlap: int = 50) -> list:
    # Imported here, not at the top: this import takes ~45s, and only text chunking needs it
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base", 
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    
    final_chunks = []
    
    for block in parsed_blocks:
        content = block.get("content", "")
        metadata = block.get("metadata", {})
        block_type = block.get("type", "")
        
        if not content:
            continue
            
        if block_type == "table":
            header = build_table_header(metadata, block.get("caption", ""))
            pieces = split_table_lines(header, content.split("\n"))

            for piece_number, piece in enumerate(pieces, start=1):
                metadata_copy = metadata.copy()
                metadata_copy["chunk_type"] = "table"
                metadata_copy["table_piece"] = f"{piece_number}/{len(pieces)}"

                final_chunks.append({
                    "page_content": piece,
                    "metadata": metadata_copy
                })
            
        elif block_type == "text":
            split_texts = text_splitter.split_text(content)
            
            for chunk in split_texts:
                metadata_copy = metadata.copy()
                metadata_copy["chunk_type"] = "text"
                
                final_chunks.append({
                    "page_content": chunk,
                    "metadata": metadata_copy
                })
                
    return final_chunks

# --- EXECUTION BLOCK (For Testing) ---
if __name__ == "__main__":
    mock_blocks = [
        {
            "type": "text", 
            "content": "Apple Inc. (AAPL) designs, manufactures and markets smartphones, personal computers, tablets, wearables and accessories. " * 20, 
            "metadata": {"ticker": "AAPL", "section": "Item 1"}
        },
        {
            "type": "table", 
            "content": "| Metric | 2023 | 2022 |\n| Revenue | $383B | $394B |", 
            "metadata": {"ticker": "AAPL", "section": "Item 8"}
        }
    ]
    
    chunks = hybrid_chunker(mock_blocks)
    
    print(f"Original blocks: {len(mock_blocks)}")
    print(f"Total chunks created: {len(chunks)}\n")
    
    for i, chunk in enumerate(chunks):
        print(f"--- Chunk {i+1} ({chunk['metadata']['chunk_type']}) ---")
        print(f"Metadata: {chunk['metadata']}")
        print(f"Content: {chunk['page_content'][:100]}...\n")