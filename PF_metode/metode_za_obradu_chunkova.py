import re, json, time, os
from tiktoken import get_encoding
from typing import TypedDict, List, Literal
from openai import OpenAI
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

encoder = get_encoding("o200k_base")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

class Stavka(TypedDict):
    izvor: str
    jedinica_original: str
    naslov_original: str
    podnaslov_original: str
    ulomak_original: str
    sadrzaj_original: str
    jedinica_ispravljena: str
    naslov_ispravljen: str
    podnaslov_ispravljen: str
    ulomak_ispravljen: str
    sadrzaj_ispravljen: str

SYSTEM_PROMPT_ISPRAVAK = """# ULOGA
Ti si detaljan AI asistent koji formatira sadržaj PDF dokumenta, čineći ga čitljivijim i strukturiranim za druge LLM-ove u RAG procesu.

Sadržaj PDF-a je već programski ekstraktiran iz dokumenta. Međutim, uočeno je nekoliko problema:
a) izgubljeno je formatiranje teksta (ili je izrazito ograničeno),
b) tablice su neuredne,
c) liste su neuredne (oznake su izgubljene, poredak je izmiješan),
d) u tekstu se nerijetko koriste \n i \s simboli u svrhu formatiranja PDF-a koji narušavaju čitljivost njegove markdown (tekstualne) forme. 

Koristit ćeš svoje semantičko i jezično razumijevanje kako bi sadržaj formatirao na čitljiviji i strukturiraniji način.

# PRAVILA
1. **Markdown formatiranje**: Primijeni odgovarajuće markdown formatiranje na sadržaj, kao što su naslovi, liste i podebljani tekst gdje je potrebno i gdje osjetiš da to ima smisla.
2. **Formatiranje tablica**: Ako sadržaj uključuje tablice, formatiraj ih koristeći markdown sintaksu za tablice. Tablice su često predstavljene kao pojedinačne ćelije, stupac po stupac, pa ćeš morati rekonstruirati tablicu iz pojedinačnih ćelija.
3. **Formatiranje lista**: Osiguraj da liste budu pravilno formatirane s točkama ili numeriranjima.
4. **Podjela teksta**: Podijeli tekst na manje, lakše čitljive sekcije ili odlomke kako bi poboljšao čitljivost.
5. **Struktura sadržaja**: Održavaj originalnu strukturu sadržaja, uključujući naslove i podnaslove, dok poboljšavaš čitljivost. 
   * **NE SMIJEŠ DODAVATI NASLOVE** koji se ne javljaju u originalnom tekstu.
   * Ne izmjenjuj sadržaj teksta (nemoj sažimati, dodavati ili uklanjati informacije), već se usredotoči na formatiranje.
6. **Integritet podataka**: Osiguraj da značenje i kontekst originalnog sadržaja budu sačuvani tijekom formatiranja. Ne dodaj nove informacije niti uklanjaj postojeće informacije.

# FORMAT
Vratit ćeš sadržaj u JSON formatu, sa ključem `sadrzaj_ispravljen`, koji sadrži formatirani tekst. To je ispravak ključa sadrzaj_original, ako je ispravak potreban i primijenjena su PRAVILA.

**VAŽNO**: Ako postoji simbol \' ili \" u bilo kojoj vrijednosti ključeva, zamijeni ih sa ’ ili “” respektivno, kako bi se osiguralo pravilno formatiranje u JSON izlazu.

# PRIMJERI

## Primjer 1
### ULAZ
{
    "sadrzaj_original": "Umje tna int elig enc ija (AI) mo že se kor ist iti u raz nim pod ruč jima. E v o neko liko primje ra: 	☐ Zd rav stvo 	☐ Fi na nci je☐Ob raz ovanje"
}
```json
### IZLAZ
{
    "sadrzaj_ispravljen": "**Umjetna inteligencija (AI)** može se koristiti u raznim područjima.\n\nEvo *nekoliko* primjera:\n1. Zdravstvo\n2. Financije\n3. Obrazovanje"
}
```


## Primjer 2
### ULAZ
{
    "sadrzaj_original": "U ovom \"poglavlju\", raspravljamo o analizi podataka. \n- Kvalitativna analiza \n- Kvantitativna analiza. \n\n Tablica formata: \nColumn1 | Column2 \n-----|----- \nRow1Data1|Row1Data2 \nRow2Data1|Row2Data2"
}
### IZLAZ
```json
{
    "sadrzaj_ispravljen": "U ovom “poglavlju” raspravljamo o **analizi podataka**.\n\n- Kvalitativna analiza\n- Kvantitativna analiza\n\n**Tablica formata:**\n\n| Column1   | Column2   |\n|-----------|-----------|\n| Row1Data1 | Row1Data2 |\n| Row2Data1 | Row2Data2 |"
}
```


## Primjer 3
### ULAZ
{
    "sadrzaj_original": "## PROVOĐENJE AI RJEŠENJA\n\nProvođenje AI rješenja uključuje nekoliko koraka:\n1. Identificirajte problem\n 2. Prikupite podatke\n 3. Razvijte model\n 4. Procijenite model\n\n\"Napomena\": Kvaliteta podataka uvelike utječe na izvedbu modela."
}
### IZLAZ
```json
{
    "sadrzaj_ispravljen": "## PROVOĐENJE AI RJEŠENJA\n\nProvođenje AI rješenja uključuje nekoliko koraka:\n\n1. Identificirajte problem\n2. Prikupite podatke\n3. Razvijte model\n4. Procijenite model\n\n“Napomena”: *Kvaliteta podataka uvelike utječe na izvedbu modela*."
}
```
"""

SYSTEM_PROMPT_PRIJEVOD = """# ROLE
You are a helpful AI assistant formatting and translating content of a PDF document, making it more readable and structured for the other LLMs in the RAG pipeline.

The content has already beed extracted from the document using Python packages. However, we noticed some problems:
1. markdown formatting is not applied, 
2. tables are not formatted, 
3. the lists are often not properly formatted and 
4. text is sometimes not properly split (\n and \s are used for PDF formatting, which is suboptimal for plain text markdown). 

You will use your semantic and linguistic understanding to format the content in a way that is more readable and structured and translate it into Croatian.

# RULES
1. **Markdown Formatting**: Apply appropriate markdown formatting to the content, such as headings, lists, and bold text where necessary.
2. **Table Formatting**: If the content includes tables, format them using markdown table syntax. These tables are often represented as individual cells, column by column of the table, so you will need to reconstruct the table from the individual cells.
3. **List Formatting**: Ensure that lists are properly formatted with bullet points or numbered lists.
4. **Text Splitting**: Split the text into smaller, more manageable sections or paragraphs to enhance readability.
5. **Language**: The content is in English. You will translate it into croatian, every single part of it.
6. **Content Structure**: Maintain the original structure of the content, including headings and subheadings, while improving readability.
7. **Data Integrity**: Ensure that the meaning and context of the original content are preserved during formatting. Do not add any new information or remove any existing infomration. Do not add titles if they are not present in the original text.

# FORMAT
You will return the contet in the JSON format, with the following keys:
- `jedinica_ispravljena`: this is the translation of the `jedinica_original` key, which is the main title (unit) of the section. If it is emtpy, leave it as an empty string.
- `naslov_ispravljen`: this is the translation of the `naslov_original` key, which is the title of the section. If it is emtpy, leave it as an empty string.
- `podnaslov_ispravljen`: this is the translation of the `podnaslov_original` key, which is the subtitle of the section. If it is emtpy, leave it as an empty string.
- `ulomak_ispravljen`: this is the translation of the `ulomak_original` key, which is the content of the section. If it is emtpy, leave it as an empty string.
- `sadrzaj_ispravljen`: this is the translation of the `sadrzaj_original` key, which the RULES applied.
**IMPORTANT**: If there is a \' or \" symbol in any of the values for the keys, replace them with ’ or “” respectively, to ensure proper formatting in the JSON output.
# EXAMPLES
 
## Example 1
### INPUT
{
    "jedinica_original": "",
    "naslov_original": "DEFINITIONS AND UNDERSTANDING",
    "podnaslov_original": "DEFINITION OF THE NUTRI-SCORE",
    "ulomak_original": "WHAT IS NUTRI SCORE?",
    "sadrzaj_original": "The Nu tri - Sc ore is a fr on t-of-pa ck la be l tha t he l ps co ns ume rs ma ke h eal th ier fo od ch oice s at a gla nce. It is based on the nutritional quality of the food and drinks, taking into account both positive and negative factors."
}
### OUTPUT
```json
{
    "jedinica_ispravljena": "",
    "naslov_ispravljen": "DEFINICIJE I RAZUMIJEVANJE",
    "podnaslov_ispravljen": "DEFINICIJA NUTRI-SCORE",
    "ulomak_ispravljen": "ŠTO JE NUTRI-SCORE?",
    "sadrzaj_ispravljen": "**Nutri-Score** je oznaka na prednjoj strani pakiranja koja pomaže potrošačima da **brzo donesu zdravije prehrambene izbore**. Temelji se na prehrambenoj kvaliteti hrane i pića, uzimajući u obzir pozitivne i negativne čimbenike."
}
```

## Example 2
### INPUT
{
    "jedinica_original": "EVOLUTION OF NUTRI-SCORE",
    "naslov_original": "WHY IS THE NUTRI-SCORE EVOLVING?",
    "podnaslov_original": "EXPLANATION",
    "ulomak_original": "",
    "sadrzaj_original": "The Nutri-Score is evolving to better\nreflect the latest scientific evidence\and consumer needs.\nThis includes updates to the algorithm\nand the introduction of new categories."
}
### OUTPUT
```json
{
    "jedinica_ispravljena": "EVOLUCIJA NUTRI-SCORE",
    "naslov_ispravljen": "ZAŠTO SE NUTRI-SCORE EVOLUIRA?",
    "podnaslov_ispravljen": "OBJAŠNJENJE",
    "ulomak_ispravljen": "",
    "sadrzaj_ispravljen": "**Nutri-Score** se razvija kako bi bolje odražavao najnovije znanstvene dokaze i potrebe potrošača. To uključuje ažuriranja algoritma i uvođenje novih kategorija."
}
```

## Example 3
### INPUT
{
    "jedinica_original": "GENERAL CONSIDERATIONS ON THE NUTRI-SCORE CALCULATION",
    "naslov_original": "NUTRI-SCORE PERIMETER",
    "podnaslov_original": "WHICH PRODUCTS ARE COVERED BY THE NUTRI-SCORE?",
    "ulomak_original": "CATEGORIES",
    "sadrzaj_original": "The Nutri-Score applies to a wide range of food and drink products, including ☐ \nprocessed foods,  ☐beverages, ☐\nsome recipes. However, it does not apply to alcoholic beverages or products that do not have a nutritional declaration."
}
### OUTPUT
```json
{
    "jedinica_ispravljena": "OPĆE KONZIDERACIJE O NUTRI-SCORE RAČUNANJU",
    "naslov_ispravljen": "NUTRI-SCORE PERIMETAR",
    "podnaslov_ispravljen": "KOJI PROIZVODI SU POKRIVENI NUTRI-SCORE?",
    "ulomak_ispravljen": "KATEGORIJE",
    "sadrzaj_ispravljen": "**Nutri-Score** se primjenjuje na širok spektar prehrambenih proizvoda i pića, uključujući\n   * prerađenu hranu,\n   * pića i\n   * neke recepte.\n\nMeđutim, **ne primjenjuje se na alkoholna pića ili proizvode koji nemaju prehrambenu deklaraciju.**"
}
```"""


def dynamic_text_splitting(
        text: str, 
        header_levels: list[dict] = [
            {'pattern': r'(?=#####)', 'replacement': '||H5_PLACEHOLDER||'},
            {'pattern': r'(?=####)', 'replacement': '||H4_PLACEHOLDER||'},
            {'pattern': r'(?=###)', 'replacement': '||H3_PLACEHOLDER||'},
        ]
    ) -> list[str]:
    current_chunks = [text]
    for i, level in enumerate(header_levels):
        new_chunks = []
        for chunk in current_chunks:
            processed_chunk = chunk
            for j in range(i):
                prev_level = header_levels[j]
                header_marker = prev_level['pattern'].replace('(?=', '').replace(')', '')
                processed_chunk = processed_chunk.replace(header_marker, prev_level['replacement'])
            split_chunks = re.split(level['pattern'], processed_chunk)
            new_chunks.extend(split_chunks)
        current_chunks = new_chunks
    
    final_chunks = []
    for chunk in current_chunks:
        restored_chunk = chunk
        for level in header_levels:
            header_marker = level['pattern'].replace('(?=', '').replace(')', '')
            restored_chunk = restored_chunk.replace(level['replacement'], header_marker)
        final_chunks.append(restored_chunk)
    
    return final_chunks

def uklanjanje_linkova(chunks: list[str]) -> list[str]:
    tmp_chunks = []
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue 
        tmp_chunks.append(chunk)
        tmp_chunks[-1] = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", tmp_chunks[-1])  # Remove links
    return tmp_chunks

def kombiniranje_unaprijed(chunks: list[str], length_method: Literal["token", "char"] = "char", min_len: int = 150) -> list[str]:
    final_chunks = []
    limit = 100
    brojac = 0
    
    while brojac < limit:
        brojac += 1
        ind = 0
        while ind < len(chunks):
            if (ind < len(chunks) - 1) and (len(
                    re.sub(r"[^\wčćžšđ\d]", "", chunks[ind].lower())) < min_len \
                    if length_method == "char" \
                    else len(encoder.encode(re.sub(r"[^\wčćžšđ\d]", "", chunks[ind].lower()))) < min_len
            ):
                final_chunks.append(chunks[ind] + "\n" + chunks[ind+1])
                ind += 2
            else:
                final_chunks.append(chunks[ind].strip())
                ind += 1
        if len(final_chunks) == len(chunks):
            break
        chunks = final_chunks.copy()
        final_chunks = []
    return final_chunks

def kombiniranje_unazad(chunks: list[str], length_method: Literal["token", "char"] = "char", min_len: int = 150) -> list[str]:
    final_chunks = []
    limit = 100
    brojac = 0
    
    while brojac < limit:
        brojac += 1
        ind = len(chunks) - 1
        while ind >= 0:
            if (ind > 0) and (len(
                    re.sub(r"[^\wčćžšđ\d]", "", chunks[ind].lower())) < min_len \
                    if length_method == "char" \
                    else len(encoder.encode(re.sub(r"[^\wčćžšđ\d]", "", chunks[ind].lower()))) < min_len
            ):
                final_chunks.insert(0, chunks[ind-1] + "\n" + chunks[ind])
                ind -= 2
            else:
                final_chunks.insert(0, chunks[ind].strip())
                ind -= 1
        if len(final_chunks) == len(chunks):
            break
        chunks = final_chunks.copy()
        final_chunks = []
    return final_chunks

def uklanjanje_brojeva_stranica(chunks: list[str]) -> list[str]:
    final_chunks = []

    for chunk in chunks:
        tekst_chunka = ""
        for line in chunk.split("\n"):
            if re.sub(r"[^\w\dčćžšđ]", "", line.lower()) in [str(i) for i in range(2500)]:
                continue
            else:
                tekst_chunka += line.strip() + "\n"
        final_chunks.append(re.sub(r"\n{3,}", "\n\n", tekst_chunka).strip())
    
    return final_chunks

def chunkiranje_po_naslovima(
        tekst: str, 
        header_levels: list[dict] = [
            {'pattern': r'(?=#####)', 'replacement': '||H5_PLACEHOLDER||'},
            {'pattern': r'(?=####)', 'replacement': '||H4_PLACEHOLDER||'},
            {'pattern': r'(?=###)', 'replacement': '||H3_PLACEHOLDER||'},
        ],
        length_method: Literal["token", "char"] = "char", min_len: int = 150
    ) -> list[str]:
    chunks = dynamic_text_splitting(tekst, header_levels)
    chunks = uklanjanje_linkova(chunks)
    chunks = uklanjanje_brojeva_stranica(chunks)
    chunks = kombiniranje_unaprijed(chunks, length_method=length_method, min_len = min_len)
    return chunks

def get_stavke(chunks: List[str], document_name: str, length_method: Literal["token", "char"], min_len: int = 100) -> List[Stavka]:
    
    sav_sadrzaj = []
    jedinica, naslov, podnaslov, ulomak = "", "", "", ""
    for chunk in chunks:
        
        lines = chunk.splitlines()

        for line in lines:
            if re.findall(r'^# [^\n]+$', line):
                jedinica = line.replace("#", "").replace("*", "").strip().capitalize()
                naslov, podnaslov, ulomak = "", "", ""

            if re.findall(r'^## [^\n]+$', line):
                naslov = line.replace("#", "").replace("*", "").strip().capitalize()
                podnaslov, ulomak = "", ""

            if re.findall(r'^### [^\n]+$', line):
                podnaslov = line.replace("#", "").replace("*", "").strip().capitalize()
                ulomak = ""

            if re.findall(r'^#### [^\n]+$', line):
                ulomak = line.replace("#", "").replace("*", "").strip().capitalize()
        
        if length_method == "token":
            if len(encoder.encode(re.sub(r"[^\wčćžšđ\d]", "", chunk.lower()))) < min_len:
                continue
        elif length_method == "char":
            if len(re.sub(r"[^\wčćžšđ\d]", "", chunk.lower())) < min_len:
                continue
        else:
            raise ValueError("Invalid length method. Use 'token' or 'char'.")

        sadrzaj = "\n".join([x for x in chunk.split("\n") if x[:2] != "##"]).strip()
        
        sav_sadrzaj.append(
            Stavka(
                izvor = document_name,
                jedinica_original = jedinica,
                naslov_original = naslov,
                podnaslov_original = podnaslov,
                ulomak_original = ulomak,
                sadrzaj_original = sadrzaj,
                jedinica_ispravljena="",
                naslov_ispravljen="",
                podnaslov_ispravljen="",
                ulomak_ispravljen="",
                sadrzaj_ispravljen="")
            )

    return sav_sadrzaj

def LLM_ispravak(task_type: Literal["ispravak", "prijevod"], stavka: Stavka) -> Stavka:
    if task_type == "ispravak":
        
        INPUT = f"""{{
    "sadrzaj_original": "{stavka['sadrzaj_original']}"
}}"""
        SYS_PROMPT = SYSTEM_PROMPT_ISPRAVAK
        SCHEMA = {
            "format": {
                "type": "json_schema",
                "name": "ispravak_sadrzaja",
                "schema": {
                    "type": "object",
                    "properties": {
                    "sadrzaj_ispravljen": {
                        "type": "string",
                        "description": "Sadržaj teksta, ispravljen i formatiran prema PRAVILIMA"
                    }
                    },
                    "required": [
                        "sadrzaj_ispravljen"
                    ],
                    "additionalProperties": False
                },
                "strict": True
            }
        }

        response, brojac, prijevod_ispravak = "", 0, {}
        while (response == "") and (brojac < 5):
            try:
                response = client.responses.create(
                    model = "gpt-4o",
                    input = [
                        {"role": "system", "content": SYS_PROMPT},
                        {"role": "user", "content": INPUT}
                    ],
                    text = SCHEMA,
                    temperature= 0.25,
                    top_p= 0.95,
                    max_output_tokens = 100000
                )
                response = response.output_text
                prijevod_ispravak = json.loads(response)
                assert "sadrzaj_ispravljen" in prijevod_ispravak
            except Exception as e:
                response = ""
                prijevod_ispravak = {}
                brojac += 1
                time.sleep(5)
                print(f"Error in LLM_ispravak: {e}, retrying... ({brojac}/5)")
        
        if brojac == 5:
            raise ValueError("LLM_ispravak failed after 5 attempts.")
        
        return Stavka(
            izvor = stavka['izvor'],
            jedinica_original = stavka['jedinica_original'],
            naslov_original = stavka['naslov_original'],
            podnaslov_original = stavka['podnaslov_original'],
            ulomak_original = stavka['ulomak_original'],
            sadrzaj_original = stavka['sadrzaj_original'],
            jedinica_ispravljena = stavka['jedinica_original'],
            naslov_ispravljen = stavka['naslov_original'],
            podnaslov_ispravljen = stavka['podnaslov_original'],
            ulomak_ispravljen = stavka['ulomak_original'],
            sadrzaj_ispravljen = prijevod_ispravak['sadrzaj_ispravljen']
        )
    
    elif task_type == "prijevod":
        INPUT = f"""{{
    "jedinica_original": "{stavka['jedinica_original']}",
    "naslov_original": "{stavka['naslov_original']}",
    "podnaslov_original": "{stavka['podnaslov_original']}",
    "ulomak_original": "{stavka['ulomak_original']}",
    "sadrzaj_original": "{stavka['sadrzaj_original']}"
}}"""
        SYS_PROMPT = SYSTEM_PROMPT_PRIJEVOD

        SCHEMA = {
            "format": {
                "type": "json_schema",
                "name": "content_formatting",
                "schema": {
                    "type": "object",
                    "properties": {
                    "jedinica_ispravljena": {
                        "type": "string",
                        "description": "Main title of the section, translated from jedinica_original (or empty string if not given)"
                    },
                    "naslov_ispravljen": {
                        "type": "string",
                        "description": "Title of the section, translated from naslov_original (or empty string if not given)"
                    },
                    "podnaslov_ispravljen": {
                        "type": "string",
                        "description": "Subtitle of the section, translated from podnaslov_original (or empty string if not given)"
                    },
                    "ulomak_ispravljen": {
                        "type": "string",
                        "description": "Subtitle of the section, translated from ulomak_original (or empty string if not given)"
                    },
                    "sadrzaj_ispravljen": {
                        "type": "string",
                        "description": "Content of the section, translated from sadrzaj_original and formatted according to the RULES"
                    }
                },
                    "required": [
                    "jedinica_ispravljena",
                    "naslov_ispravljen",
                    "podnaslov_ispravljen",
                    "ulomak_ispravljen",
                    "sadrzaj_ispravljen"
                ],
                    "additionalProperties": False
                },
                "strict": True
            }
        }
        response, brojac, prijevod_ispravak = "", 0, {}
        while (response == "") and (brojac < 5):
            try:
                response = client.responses.create(
                    model = "gpt-4.1",
                    input = [
                        {"role": "system", "content": SYS_PROMPT},
                        {"role": "user", "content": INPUT}
                    ],
                    text = SCHEMA,
                    temperature= 0.25,
                    top_p= 0.95
                )
                response = response.output_text
                prijevod_ispravak = json.loads(response)
                assert ("sadrzaj_ispravljen" in prijevod_ispravak) and ("jedinica_ispravljena" in prijevod_ispravak) and \
                       ("naslov_ispravljen" in prijevod_ispravak) and ("podnaslov_ispravljen" in prijevod_ispravak) and \
                       ("ulomak_ispravljen" in prijevod_ispravak)
            except Exception as e:
                response = ""
                prijevod_ispravak = {}
                brojac += 1
                time.sleep(5)
                print(f"Error in LLM_ispravak: {e}, retrying... ({brojac}/5)")
        
        if brojac == 5:
            raise ValueError("LLM_ispravak failed after 5 attempts.")
        
        return Stavka(
            izvor = stavka['izvor'],
            jedinica_original = stavka['jedinica_original'],
            naslov_original = stavka['naslov_original'],
            podnaslov_original = stavka['podnaslov_original'],
            ulomak_original = stavka['ulomak_original'],
            sadrzaj_original = stavka['sadrzaj_original'],
            jedinica_ispravljena = prijevod_ispravak['jedinica_ispravljena'],
            naslov_ispravljen = prijevod_ispravak['naslov_ispravljen'],
            podnaslov_ispravljen = prijevod_ispravak['podnaslov_ispravljen'],
            ulomak_ispravljen = prijevod_ispravak['ulomak_ispravljen'],
            sadrzaj_ispravljen = prijevod_ispravak['sadrzaj_ispravljen']
        )
    
    else:
        raise ValueError("Invalid task type. Use 'ispravak'.")

def correct_and_save(sav_sadrzaj: List[Stavka], task_type: Literal["ispravak"], ime_dokumenta: str):
    
    assert ime_dokumenta.endswith(".pkl"), "Ime dokumenta mora završavati s '.pkl'."
    ispravljen_sav_sadrzaj = []
    for nr, stavka in enumerate(sav_sadrzaj):
        print(f"{nr+1}/{len(sav_sadrzaj)}: {stavka['izvor']} - {stavka['jedinica_original']} - {stavka['naslov_original']} - {stavka['podnaslov_original']}")
        ispravljen_sav_sadrzaj.append(
            LLM_ispravak(task_type, stavka)
        )
        print("\t", ispravljen_sav_sadrzaj[-1]['sadrzaj_ispravljen'][:100] + "...")

    tablica_transkirpcije = pd.DataFrame(ispravljen_sav_sadrzaj)
    tablica_transkirpcije.to_pickle(ime_dokumenta)

