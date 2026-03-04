import re
from typing import List, Dict, Optional
import tiktoken
from typing import TypedDict, Optional, Required


class TipRegije(TypedDict, total=False):
    type: str
    tag: Optional[str]
    start: Required[int]
    end: Required[int]


class CustomChunker:
    def __init__(
            self, 
            tokenizer: str = "o200k_base",
            max_tokens: int = 500,
            overlap: int = 50,
            zakljucane: List[str] = ["HOTSPOT", "TABLE", "FLIPCARD", "COMPARE"],
            parcijalno_zakljucane: List[str] = ["SLIDER", "VIDEO", "AUDIO", "AUDIOZAPIS"]
    ):
        self._tokenizer = tiktoken.get_encoding(tokenizer)
        self._max_tokens = max_tokens
        self._overlap = overlap
        self._zakljucane = zakljucane 
        self._parcijalno_zakljucane = parcijalno_zakljucane 

        self._tag_wrap_re = lambda tag: re.compile(rf"(\|\|{tag}_START\|\|(?:\s*<\|[^|]*\|>\n)?)(.*?)(\|\|{tag}_END\|\|)", re.DOTALL)

    def _get_tip_regije(self, type: str, tag: Optional[str], start: int, end: int) -> TipRegije:
        return TipRegije(**{"type": type, "tag": tag, "start": start, "end": end})
    
    def _get_chunks_po_duljini(self, tokens: List[int]) -> List[List[int]]:
        i = 0
        chunkovi = []
        step = self._max_tokens - self._overlap
        while i < len(tokens):
            chunkovi += [tokens[i : i + self._max_tokens]]
            # yield tokens[i : i + self._max_tokens]
            i += step
        return chunkovi

    def _get_specijalne_regije(self, text: str, zakljucane: List[str], parcijalno_zakljucane: List[str]) -> List[TipRegije]:
        specijalne_regije, regija_specs = [], []

        for oznaka in zakljucane:
            regija_specs.append(
                (oznaka, re.compile(rf"\|\|{oznaka}_START\|\|"), re.compile(rf"\|\|{oznaka}_END\|\|"), "zakljucane")
            )

        for oznaka in parcijalno_zakljucane:
            regija_specs.append(
                (oznaka, re.compile(rf"\|\|{oznaka}_START\|\|"), re.compile(rf"\|\|{oznaka}_END\|\|"), "djelomicno_zakljucane")
            )

        for oznaka, start_re, end_re, tip in regija_specs:
            for regex_matches in start_re.finditer(text):
                start_index = regex_matches.start()
                end_match = end_re.search(text, regex_matches.end())
                if not end_match:
                    continue
                specijalne_regije.append(self._get_tip_regije(tip, oznaka, start_index, end_match.end()))
        return sorted(specijalne_regije, key=lambda r: r["start"])
    
    def _ispuni_prazne_regije(self, text: str, specijalne_regije: List[TipRegije]) -> List[Dict]:
        full = []
        
        kraj_prosle_specijalne_regije = 0
        for specijalna_regija in specijalne_regije:
            
            if specijalna_regija["start"] > kraj_prosle_specijalne_regije:
                full.append(self._get_tip_regije("plain", None, kraj_prosle_specijalne_regije, specijalna_regija["start"])) ## prvo dodajemo sve prije ove regije, a nakon prošle - sve izmeđ dviju regija dakle
            
            full.append(specijalna_regija)
            kraj_prosle_specijalne_regije = specijalna_regija["end"]

        if kraj_prosle_specijalne_regije < len(text):
            full.append(self._get_tip_regije("plain", None, kraj_prosle_specijalne_regije, len(text)))
        
        return full
    
    def _split_tags(self, subtext: str, tag: str):

        m = self._tag_wrap_re(tag).search(subtext)

        if not m:
            return "", subtext, ""
        return m.group(1), m.group(2), m.group(3)
    
    def chunk_document(self, text: str) -> List[str]:
        regions = self._get_specijalne_regije(text, self._zakljucane, self._parcijalno_zakljucane)
        regions = self._ispuni_prazne_regije(text, regions)

        chunks = []
        for R in regions:
            sub = text[R['start']:R['end']]
            ids = self._tokenizer.encode(sub)

            if R['type'] == 'zakljucane':
                chunks.append("\n" + sub + "\n")

            elif R['type'] == 'djelomicno_zakljucane':
                header, body, footer = self._split_tags(sub, R['tag'])
                body_ids = self._tokenizer.encode(body)
                
                # Extract extra_info if it exists in the header
                extra_info = ""
                extra_info_match = re.search(r"\s*(<\|[^|]*\|>)", header)
                if extra_info_match:
                    extra_info = extra_info_match.group(0)
                
                chunkovi = self._get_chunks_po_duljini(body_ids)
                
                for i, win in enumerate(chunkovi):

                    decoded_content = self._tokenizer.decode(win)
                    
                    if "video" in extra_info.lower():
                        counter = f"\nKOMAD {i+1}/{len(chunkovi)}\n"
                    else:
                        counter = f"\n"

                    if (i == 0) and (i == len(chunkovi) - 1):
                        content = f"\n{header}{counter}{decoded_content.rstrip()}\n{footer}\n"

                    elif (i == 0) and (i != len(chunkovi) - 1):
                        content = f"\n{header}{counter}{decoded_content.rstrip()}...\n"

                    elif (i != 0) and (i == len(chunkovi) - 1):
                        content = f"\n{extra_info}{counter}... {decoded_content}\n{footer}\n"

                    else:
                        content = f"\n{extra_info}{counter}... {decoded_content.rstrip()} ...\n"

                    chunks.append(content)
            else:
                for win in self._get_chunks_po_duljini(ids):
                    chunks.append(self._tokenizer.decode(win))


        return chunks