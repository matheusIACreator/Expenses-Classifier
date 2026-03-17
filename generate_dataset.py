"""
Gerador de dataset sintético de transações bancárias
Suporta: API Anthropic | Ollama local | Modo offline (seed pré-escrito)

Uso:
  python generate_dataset.py                         # usa ANTHROPIC_API_KEY do ambiente
  python generate_dataset.py --ollama                # usa Ollama local (llama3.2)
  python generate_dataset.py --offline               # gera sem LLM, usando seed pré-escrito
  python generate_dataset.py --samples 150           # 150 amostras por categoria
  python generate_dataset.py --preview               # preview de 5 por categoria
"""

import csv
import random
import time
import argparse
import sys
import os
from collections import Counter

SEED_TEMPLATES = {
    "Alimentação": [
        "PINGO DOCE {cidade_pt}", "LIDL PORTUGAL {cidade_pt}", "CONTINENTE MODELO {cidade_pt}",
        "MERCADONA {cidade_pt}", "ALDI {cidade_pt}", "MINIPRECO {cidade_pt}",
        "GLOVO*DELIVERY {cidade_pt}", "UBER EATS {cidade_br}", "IFOOD*{marca_rest}",
        "MCDONALDS {cidade_pt}", "BURGER KING {cidade_pt}", "SUBWAY {cidade_pt}",
        "STARBUCKS {cidade_pt}", "NESPRESSO {cidade_pt}",
        "REST {nome_rest} {cidade_pt}", "CAFETARIA {nome_rest}", "PASTELARIA {nome_rest}",
        "SUPERMERCADO {nome_rest} {cidade_br}", "PADARIA {nome_rest} {cidade_br}",
        "RESTAURANTE {nome_rest} {cidade_br}", "LANCHONETE {nome_rest} {cidade_br}",
        "HORTIFRUTI {cidade_br}", "EXTRA HIPER {cidade_br}", "PAO DE ACUCAR {cidade_br}",
        "TACO BELL {cidade_pt}", "KFC {cidade_pt}", "PIZZA HUT {cidade_pt}",
        "DOMINOS PIZZA {cidade_pt}", "TELEPIZZA {cidade_pt}",
    ],
    "Transporte": [
        "UBER*TRIP {codigo}", "BOLT*{codigo} {cidade_pt}", "CABIFY {cidade_pt}",
        "CP COMBOIOS PORTUGAL", "CARRIS METROPOLITANA", "METRO DE LISBOA",
        "METRO DO PORTO", "STCP {cidade_pt}", "TRANSTEJO SOFLUSA",
        "GALP ENERGIA {cidade_pt}", "BP PORTUGAL {cidade_pt}", "REPSOL {cidade_pt}",
        "PRIO COMBUSTIVEIS {cidade_pt}", "SHELL {cidade_pt}",
        "EMEL ESTACIONAMENTO {cidade_pt}", "EMPARK {cidade_pt}", "SABA PARK {cidade_pt}",
        "RENTALCARS {codigo}", "EUROPCAR {cidade_pt}", "HERTZ {cidade_pt}",
        "FLIXBUS {cidade_pt}", "REDE EXPRESSOS {cidade_pt}",
        "UBER TRIP {cidade_br}", "99APP {cidade_br}", "INDRIVER {cidade_br}",
        "METRO {cidade_br}", "SPTRANS {cidade_br}", "BILHETE UNICO {cidade_br}",
        "POSTO {nome_rest} COMBUSTIVEL {cidade_br}",
    ],
    "Moradia": [
        "EDP COMERCIAL ENERGIA", "EDP DISTRIBUICAO {cidade_pt}",
        "GALP GAS NATURAL {cidade_pt}", "ENDESA PORTUGAL",
        "AGUAS DE LISBOA", "AGUAS DO PORTO", "AGUAS DO MONDEGO",
        "NOS FIXO {codigo}", "MEO RESIDENCIAL {codigo}", "VODAFONE CASA {codigo}",
        "CONDOMINIO {nome_rest} {cidade_pt}", "ADMINISTRACAO CONDOMINIO {cidade_pt}",
        "SEGURO MULTIRISCOS {nome_rest}", "FIDELIDADE SEGUROS {codigo}",
        "IKEA {cidade_pt}", "LEROY MERLIN {cidade_pt}", "AKI PORTUGAL {cidade_pt}",
        "CELPA {cidade_br}", "CEMIG {cidade_br}", "COPEL {cidade_br}",
        "SABESP {cidade_br}", "COPASA {cidade_br}",
        "NET VIVO {cidade_br}", "CLARO RESIDENCIAL {cidade_br}", "OI FIBRA {cidade_br}",
        "CONDOMINIO {nome_rest} {cidade_br}", "SEGURO RESIDENCIAL {nome_rest}",
    ],
    "Saúde": [
        "FARMACIA {nome_rest} {cidade_pt}", "WELLS FARMACIA {cidade_pt}",
        "HOLON FARMACIA {cidade_pt}", "FARMACIA CENTRAL {cidade_pt}",
        "HOSPITAL CUF {cidade_pt}", "HOSPITAL DA LUZ {cidade_pt}",
        "HOSPITAL PRIVADO {nome_rest}", "CLINICA {nome_rest} {cidade_pt}",
        "DR CONSULTAS {cidade_pt}", "MEDICINA NO TRABALHO {cidade_pt}",
        "DENTISTA {nome_rest} {cidade_pt}", "ORTODONTIA {nome_rest}",
        "GINECOLOGIA {nome_rest} {cidade_pt}", "DERMATOLOGIA {nome_rest}",
        "MULTIOPTICAL {cidade_pt}", "VISION BOX {cidade_pt}",
        "MEDLAB {cidade_pt}", "LABORATORIO {nome_rest} {cidade_pt}",
        "DROGARIA {nome_rest} {cidade_br}", "ULTRAFARMA {cidade_br}",
        "RAIA DROGASIL {cidade_br}", "FARMACIA {nome_rest} {cidade_br}",
        "EINSTEIN SAUDE {cidade_br}", "FLEURY {cidade_br}", "HAPVIDA {cidade_br}",
        "UNIMED {cidade_br}", "AMIL SAUDE {cidade_br}",
    ],
    "Lazer": [
        "NETFLIX PORTUGAL {codigo}", "SPOTIFY PREMIUM {codigo}",
        "YOUTUBE PREMIUM {codigo}", "APPLE TV {codigo}", "HBO MAX {codigo}",
        "DISNEY PLUS {codigo}", "AMAZON PRIME {codigo}",
        "NOS CINEMAS {cidade_pt}", "UCI CINEMAS {cidade_pt}", "MEDEIA FILMES {cidade_pt}",
        "HOLMES PLACE {cidade_pt}", "VIRGIN ACTIVE {cidade_pt}", "SOLINCA {cidade_pt}",
        "FIT4LESS {cidade_pt}", "GINASIO {nome_rest} {cidade_pt}",
        "STEAM {codigo}", "PLAYSTATION {codigo}", "XBOX GAMEPASS {codigo}",
        "FNAC ESPETACULOS {cidade_pt}", "TICKETLINE {cidade_pt}",
        "BOOKING COM {cidade_pt}", "AIRBNB {codigo}",
        "GLOBOPLAY {cidade_br}", "DEEZER {cidade_br}",
        "CINEMARK {cidade_br}", "CINESYSTEM {cidade_br}",
        "SMART FIT {cidade_br}", "BODYTECH {cidade_br}",
        "INGRESSO COM {cidade_br}", "SYMPLA {cidade_br}",
    ],
    "Compras": [
        "AMAZON EU SARL {codigo}", "AMAZON {codigo}", "ALIEXPRESS {codigo}",
        "ZARA {cidade_pt}", "H M {cidade_pt}", "MANGO {cidade_pt}",
        "PULL AND BEAR {cidade_pt}", "BERSHKA {cidade_pt}", "MASSIMO DUTTI {cidade_pt}",
        "FNAC PORTUGAL {cidade_pt}", "WORTEN {cidade_pt}", "RADIO POPULAR {cidade_pt}",
        "EL CORTE INGLES {cidade_pt}", "PRIMARK {cidade_pt}",
        "SPORT ZONE {cidade_pt}", "DECATHLON {cidade_pt}",
        "AMERICAN VINTAGE {cidade_pt}", "COLUMBIA {cidade_pt}",
        "SHOPEE {codigo}", "MERCADO LIVRE {cidade_br}",
        "AMERICANAS {cidade_br}", "MAGAZINE LUIZA {cidade_br}",
        "RENNER {cidade_br}", "C E A {cidade_br}", "RIACHUELO {cidade_br}",
        "KABUM {codigo}", "AMAZON COM BR {codigo}",
        "CENTAURO {cidade_br}", "NETSHOES {cidade_br}",
    ],
    "Serviços": [
        "NOS COMUNICACOES {codigo}", "MEO TELEMOVEL {codigo}", "VODAFONE PT {codigo}",
        "GOOGLE ONE {codigo}", "GOOGLE STORAGE {codigo}",
        "MICROSOFT 365 {codigo}", "ADOBE CC {codigo}", "DROPBOX {codigo}",
        "GITHUB {codigo}", "CHATGPT PLUS {codigo}", "OPENAI {codigo}",
        "LINKEDIN PREMIUM {codigo}", "COURSERA {codigo}", "UDEMY {codigo}",
        "MULTIDATA {cidade_pt}", "CTT EXPRESSO {cidade_pt}", "DHL {cidade_pt}",
        "DPD PORTUGAL {cidade_pt}", "FEDEX {cidade_pt}", "UPS {cidade_pt}",
        "CLARO MOVEL {codigo}", "VIVO {codigo}", "TIM {codigo}", "OI {codigo}",
        "CORREIOS {cidade_br}", "JADLOG {cidade_br}", "TOTAL EXPRESS {cidade_br}",
        "AWS {codigo}", "DIGITALOCEAN {codigo}", "CLOUDFLARE {codigo}",
    ],
    "Outros": [
        "MB WAY PAGAMENTO {codigo}", "MULTIBANCO {cidade_pt} {codigo}",
        "LEVANTAMENTO ATM {cidade_pt}", "DEPOSITO NUMERARIO {cidade_pt}",
        "TRANSFERENCIA PARA {nome_rest}", "TRANSFERENCIA DE {nome_rest}",
        "SEPA TRANSFERENCIA {codigo}", "PAGAMENTO REFERENCIA {codigo}",
        "CGDIRECTA TRANSFER {codigo}", "MILLENNIUM BCP {codigo}",
        "NOVO BANCO {codigo}", "SANTANDER {codigo}",
        "PIX TRANSFERENCIA {codigo}", "TED {nome_rest} {codigo}",
        "DOC {nome_rest} {codigo}", "SAQUE ATM {cidade_br}",
        "CAIXA ECONOMICA {cidade_br}", "BRADESCO {codigo}",
        "NUBANK {codigo}", "ITAU {codigo}", "BANCO DO BRASIL {codigo}",
        "PAGAMENTO BOLETO {codigo}", "DEBITO AUTOMATICO {nome_rest}",
    ]
}

CIDADES_PT = ["LISBOA", "PORTO", "BRAGA", "COIMBRA", "SETUBAL", "FARO", "AVEIRO",
              "ALMADA", "CASCAIS", "SINTRA", "LOURES", "FUNCHAL", "OEIRAS"]
CIDADES_BR = ["SAO PAULO", "RIO DE JANEIRO", "BELO HORIZONTE", "CURITIBA",
              "PORTO ALEGRE", "SALVADOR", "BRASILIA", "FORTALEZA", "RECIFE", "MANAUS"]
NOMES_REST = ["SILVA", "SANTOS", "FERREIRA", "COSTA", "RODRIGUES", "OLIVEIRA",
              "PEREIRA", "LIMA", "CARVALHO", "ALVES", "MONTEIRO", "MARQUES"]
MARCAS_REST = ["BURGUER", "SUSHI", "PIZZA", "PASTA", "TACOS", "RAMEN", "GRILL", "BAR"]


def _fill(template: str) -> str:
    return (template
        .replace("{cidade_pt}", random.choice(CIDADES_PT))
        .replace("{cidade_br}", random.choice(CIDADES_BR))
        .replace("{nome_rest}", random.choice(NOMES_REST))
        .replace("{marca_rest}", random.choice(MARCAS_REST))
        .replace("{codigo}", f"{random.randint(1000, 9999)}")
    )


def gerar_offline(categoria: str, n: int) -> list:
    templates = SEED_TEMPLATES[categoria]
    descricoes = []
    attempts = 0
    while len(descricoes) < n and attempts < n * 5:
        desc = _fill(random.choice(templates))
        if desc not in descricoes:
            descricoes.append(desc)
        attempts += 1
    return descricoes[:n]


def gerar_anthropic(categoria: str, n: int) -> list:
    try:
        import anthropic
    except ImportError:
        print("\n[!] anthropic nao instalado. Use: pip install anthropic")
        sys.exit(1)

    client = anthropic.Anthropic()
    exemplos = ", ".join([_fill(t) for t in SEED_TEMPLATES[categoria][:4]])

    prompt = f"""Gera {n} descricoes de transacoes bancarias realistas para a categoria "{categoria}".

Regras:
- Mistura PT/PT e PT/BR naturalmente
- Formato de extrato bancario: MAIUSCULAS, asteriscos, codigos, cidades
- Exemplos de referencia: {exemplos}
- Cada descricao numa linha separada, sem numeracao, sem explicacao

Gera exatamente {n} descricoes:"""

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}]
    )
    linhas = [l.strip() for l in response.content[0].text.strip().split("\n") if l.strip()]
    return linhas[:n]


def gerar_ollama(categoria: str, n: int, model: str = "llama3.2") -> list:
    try:
        import requests
    except ImportError:
        print("\n[!] requests nao instalado. Use: pip install requests")
        sys.exit(1)

    exemplos = ", ".join([_fill(t) for t in SEED_TEMPLATES[categoria][:4]])
    prompt = f"""Gera {n} descricoes de transacoes bancarias para "{categoria}".
Formato extrato bancario em MAIUSCULAS. Exemplos: {exemplos}
Responde apenas com as descricoes, uma por linha:"""

    resp = requests.post("http://localhost:11434/api/generate", json={
        "model": model, "prompt": prompt, "stream": False
    }, timeout=180)
    resp.raise_for_status()
    linhas = [l.strip() for l in resp.json()["response"].strip().split("\n") if l.strip()]
    return linhas[:n]


def gerar_dataset(n_por_categoria=100, output_path="transactions_dataset.csv",
                  modo="offline", ollama_model="llama3.2"):
    print(f"\nGerando dataset — modo: {modo.upper()}")  
    print(f"{n_por_categoria} amostras x {len(SEED_TEMPLATES)} categorias = {n_por_categoria * len(SEED_TEMPLATES)} transacoes\n")

    all_rows = []
    batch_size = 5

    for categoria in SEED_TEMPLATES:
        print(f"  [{categoria}]...", end=" ", flush=True)
        descricoes = []
        batches = (n_por_categoria + batch_size - 1) // batch_size

        for _ in range(batches):
            n_batch = min(batch_size, n_por_categoria - len(descricoes))
            if modo == "anthropic":
                batch = gerar_anthropic(categoria, n_batch)
            elif modo == "ollama":
                batch = gerar_ollama(categoria, n_batch, ollama_model)
            else:
                batch = gerar_offline(categoria, n_batch)
            descricoes.extend(batch)
            if modo != "offline":
                time.sleep(0.3)

        for desc in descricoes[:n_por_categoria]:
            all_rows.append({"description": desc, "category": categoria})
        print(f"ok ({min(len(descricoes), n_por_categoria)})")

    random.shuffle(all_rows)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["description", "category"])
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nSalvo em: {output_path}")
    print(f"Total: {len(all_rows)} amostras\n")
    print("Distribuicao:")
    for cat, count in sorted(Counter(r["category"] for r in all_rows).items()):
        bar = "=" * (count // max(1, n_por_categoria // 10))
        print(f"  {cat:<15} {bar} {count}")

    return output_path


def preview(modo="offline", ollama_model="llama3.2"):
    print("\n=== PREVIEW (5 amostras por categoria) ===\n")
    for categoria in SEED_TEMPLATES:
        print(f"[{categoria}]")
        if modo == "anthropic":
            amostras = gerar_anthropic(categoria, 5)
        elif modo == "ollama":
            amostras = gerar_ollama(categoria, 5, ollama_model)
        else:
            amostras = gerar_offline(categoria, 5)
        for a in amostras:
            print(f"  {a}")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gerador de dataset de transacoes bancarias")
    parser.add_argument("--samples", type=int, default=100, help="Amostras por categoria (padrao: 100)")
    parser.add_argument("--output", default="transactions_dataset.csv", help="Caminho do CSV de saida")
    parser.add_argument("--anthropic", action="store_true", help="Usa API Anthropic (requer ANTHROPIC_API_KEY)")
    parser.add_argument("--ollama", action="store_true", help="Usa Ollama local")
    parser.add_argument("--offline", action="store_true", help="Gera sem LLM (seed pre-escrito)")
    parser.add_argument("--model", default="llama3.2", help="Modelo Ollama (padrao: llama3.2)")
    parser.add_argument("--preview", action="store_true", help="Mostra 5 amostras por categoria e sai")
    args = parser.parse_args()

    if args.ollama:
        modo = "ollama"
    elif args.offline:
        modo = "offline"
    elif args.anthropic or os.getenv("ANTHROPIC_API_KEY"):
        modo = "anthropic"
    else:
        print("Nenhum modo especificado. Usando --offline\n")
        modo = "offline"

    if args.preview:
        preview(modo=modo, ollama_model=args.model)
    else:
        gerar_dataset(
            n_por_categoria=args.samples,
            output_path=args.output,
            modo=modo,
            ollama_model=args.model
        )