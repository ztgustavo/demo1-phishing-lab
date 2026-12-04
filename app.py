"""
Laboratório Interativo — Demo 1: Detector de URLs Maliciosas com Machine Learning
MBA Cyber Security (FIAP) — AI & Robotics Trends

Pronto para deploy gratuito no Streamlit Community Cloud (share.streamlit.io).
"""

from __future__ import annotations

import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

DATA_URL = (
    "https://raw.githubusercontent.com/ahirtonlopes/"
    "AI-and-Robotics-Trends/main/Datasets/url_data.csv"
)

PRESET_URLS = [
    ("google.com", "legítima"),
    ("fiap.com.br", "legítima"),
    ("github.com/ahirtonlopes", "legítima"),
    ("paypa1-secure-login.com/verify/account", "maliciosa"),
    ("secure-itau.com.br-atualizacao.top/login.php", "maliciosa"),
    ("accounts.google.com.verify-session.ru/signin", "maliciosa"),
    ("192.168.4.7/wp-admin/login.php", "maliciosa"),
    ("empresa-2015-promocao.com/file.exe", "maliciosa"),
]


def limpar_url(u: Any) -> str:
    s = re.sub(r"\s+", "", str(u).lower())
    s = re.sub(r"^https?://", "", s)
    s = re.sub(r"^www\.", "", s)
    return s.rstrip("/")


def find_or_download_dataset() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [
        here / "url_data.csv",
        here / "Datasets" / "url_data.csv",
        here.parents[2] / "Datasets" / "url_data.csv" if len(here.parents) >= 3 else here / "url_data.csv",
        Path("/tmp/url_data.csv"),
    ]
    for p in candidates:
        if p.exists():
            return p
    target = Path("/tmp/url_data.csv")
    urllib.request.urlretrieve(DATA_URL, target)
    return target


@st.cache_data(show_spinner="Baixando e preparando a base de URLs (~420 mil linhas)...")
def load_dataset_cache() -> dict[str, Any]:
    csv_path = find_or_download_dataset()
    raw = pd.read_csv(csv_path)
    labels = (raw["label"] == "bad").astype(np.int8)
    raw_urls = raw["url"].astype(str)
    clean_urls = raw_urls.map(limpar_url)

    df_raw = pd.DataFrame({"url": raw_urls, "malicioso": labels})
    df_clean = pd.DataFrame({"url": clean_urls, "malicioso": labels})
    return {
        "total_raw": len(raw),
        "raw_df": df_raw,
        "raw_dedup": df_raw.drop_duplicates("url"),
        "clean_df": df_clean,
        "clean_dedup": df_clean.drop_duplicates("url"),
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_attacks": int(tp + fn),
        "total_legit": int(tn + fp),
    }


@st.cache_resource(max_entries=12, show_spinner="Treinando TF-IDF + Regressão Logística...")
def train_model_cached(
    sample_size: int,
    clean_url: bool,
    dedup: bool,
    test_size: float,
    stratify: bool,
    analyzer: str,
    ngram_min: int,
    ngram_max: int,
    max_features: int,
    sublinear_tf: bool,
    balanced: bool,
    c_val: float,
    seed: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cache = load_dataset_cache()

    total_raw = cache["total_raw"]
    if clean_url and dedup:
        df = cache["clean_dedup"]
    elif clean_url and not dedup:
        df = cache["clean_df"]
    elif not clean_url and dedup:
        df = cache["raw_dedup"]
    else:
        df = cache["raw_df"]

    dups_removed = total_raw - len(df)
    if sample_size > 0 and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=seed)

    strat = df["malicioso"] if stratify else None
    treino, teste = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=strat
    )

    vec = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=(ngram_min, max(ngram_min, ngram_max)),
        max_features=max_features,
        sublinear_tf=sublinear_tf,
    )
    X_tr = vec.fit_transform(treino["url"])
    X_te = vec.transform(teste["url"])

    modelo = LogisticRegression(
        C=c_val,
        max_iter=1000,
        class_weight="balanced" if balanced else None,
        random_state=seed,
    )
    modelo.fit(X_tr, treino["malicioso"])

    y_test = teste["malicioso"].to_numpy()
    probs_test = modelo.predict_proba(X_te)[:, 1]
    m_dummy = compute_metrics(y_test, np.zeros_like(y_test))

    # Curva de trade-off
    thresholds = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    curve = []
    for t in thresholds:
        mt = compute_metrics(y_test, (probs_test >= t).astype(int))
        curve.append({"threshold": t, "recall": mt["recall"], "precision": mt["precision"]})

    # Top pesos (interpretabilidade)
    nomes = np.array(vec.get_feature_names_out())
    pesos = modelo.coef_[0]
    ordem = np.argsort(pesos)
    min_len = 4 if (analyzer != "word" and ngram_max >= 4) else (3 if analyzer != "word" and ngram_max >= 3 else 1)
    elegiveis = [int(i) for i in ordem if len(nomes[i]) >= min_len]
    if len(elegiveis) < 20:
        elegiveis = [int(i) for i in ordem]

    top_mal = pd.DataFrame(
        [{"termo": str(nomes[i]), "peso": round(float(pesos[i]), 3)} for i in elegiveis[-12:][::-1]]
    )
    top_leg = pd.DataFrame(
        [{"termo": str(nomes[i]), "peso": round(float(pesos[i]), 3)} for i in elegiveis[:12]]
    )

    return {
        "modelo": modelo,
        "vec": vec,
        "y_test": y_test,
        "probs_test": probs_test,
        "baseline": m_dummy,
        "curve": pd.DataFrame(curve),
        "top_mal": top_mal,
        "top_leg": top_leg,
        "vocab_size": int(len(nomes)),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "data_stats": {
            "total_raw": total_raw,
            "dups_removed": dups_removed,
            "used_rows": len(df),
            "train_rows": len(treino),
            "test_rows": len(teste),
            "pct_malicious": float(df["malicioso"].mean()),
        },
    }


def explain_url(
    modelo: LogisticRegression,
    vec: TfidfVectorizer,
    clean_url: bool,
    url: str,
    threshold: float,
) -> dict[str, Any]:
    cleaned = limpar_url(url) if clean_url else str(url)
    X = vec.transform([cleaned])
    prob = float(modelo.predict_proba(X)[0, 1])
    verdict = "BLOQUEAR" if prob >= threshold else "LIBERAR"

    nomes = vec.get_feature_names_out()
    pesos = modelo.coef_[0]
    row = X.tocoo()
    contribs = [
        {"termo": str(nomes[i]), "contrib": round(float(v * pesos[i]), 3)}
        for i, v in zip(row.col, row.data)
    ]
    contribs.sort(key=lambda x: x["contrib"], reverse=True)
    tokens = vec.build_analyzer()(cleaned)
    return {
        "cleaned": cleaned,
        "prob": prob,
        "verdict": verdict,
        "intercept": round(float(modelo.intercept_[0]), 3),
        "tokens": tokens,
        "unique_tokens": len(set(tokens)),
        "matched": len(contribs),
        "push_mal": [c for c in contribs if c["contrib"] > 0][:8],
        "push_leg": [c for c in contribs if c["contrib"] < 0][-8:][::-1],
    }


def plot_confusion_matrix(m: dict[str, Any]):
    mat = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    labels_txt = [
        [f"{m['tn']:,}\n(OK)", f"{m['fp']:,}\n(Alarme falso)"],
        [f"{m['fn']:,}\n(Passou!)", f"{m['tp']:,}\n(Ataque pego!)"],
    ]
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")
    ax.imshow(mat, cmap="Blues", aspect="auto")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Prev: Legítimo", "Prev: Malicioso"], color="#e6edf7", fontsize=9)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Real: Legítimo", "Real: Malicioso"], color="#e6edf7", fontsize=9)
    for r in range(2):
        for c in range(2):
            bg_val = mat[r, c] / max(mat.max(), 1)
            txt_color = "#f8fafc" if bg_val > 0.55 else "#0f172a"
            if r == 1 and c == 0:
                txt_color = "#ffe4e6" if bg_val > 0.55 else "#be123c"
            ax.text(c, r, labels_txt[r][c], ha="center", va="center", color=txt_color, fontweight="bold", fontsize=10)
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    fig.tight_layout()
    return fig


def plot_tradeoff_curve(curve: pd.DataFrame, current_threshold: float):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#111827")
    ax.plot(curve["threshold"], curve["recall"] * 100, marker="o", color="#22c55e", linewidth=2.2, label="Recall (ataques pegos)")
    ax.plot(curve["threshold"], curve["precision"] * 100, marker="o", color="#38bdf8", linewidth=2.2, label="Precision (alertas reais)")
    ax.axvline(current_threshold, color="#f59e0b", linestyle="--", linewidth=1.8, label=f"Limiar atual ({current_threshold:.2f})")
    ax.set_xlim(0.05, 1.0)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Limiar de decisão (Threshold)", color="#cbd5e1", fontsize=9)
    ax.set_ylabel("%", color="#cbd5e1", fontsize=9)
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax.grid(True, linestyle=":", alpha=0.25, color="#94a3b8")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    fig.tight_layout()
    return fig


def default_config() -> dict[str, Any]:
    return {
        "sample_size": 50000,
        "clean_url": True,
        "dedup": True,
        "stratify": True,
        "test_size": 0.20,
        "seed": 42,
        "analyzer": "word",
        "ngram_min": 1,
        "ngram_max": 1,
        "max_features": 80000,
        "sublinear_tf": True,
        "balanced": False,
        "c_val": 1.0,
    }


def sync_form_widgets(cfg: dict[str, Any]) -> None:
    for k, v in cfg.items():
        st.session_state[f"f_{k}"] = v


def init_state() -> None:
    if "applied" not in st.session_state:
        st.session_state.applied = default_config()
        sync_form_widgets(st.session_state.applied)
    if "threshold" not in st.session_state:
        st.session_state.threshold = 0.50
    if "history" not in st.session_state:
        st.session_state.history = []
    if "last_sig" not in st.session_state:
        st.session_state.last_sig = None
    if "tour_step" not in st.session_state:
        st.session_state.tour_step = 0
    if "tour_q1" not in st.session_state:
        st.session_state.tour_q1 = None


TOUR_TOTAL_STEPS = 6

TOUR_META = {
    1: ("A armadilha da Acurácia", "👇 Olhe os 6 cartões destacados logo abaixo"),
    2: ("Lendo a Matriz de Confusão", "👇 Role um pouco até o bloco destacado em verde-água acima da Matriz de Confusão"),
    3: ("Deixando o alarme mais sensível (Balanceamento)", "👇 Compare os 6 cartões logo abaixo — o Preset 2 foi ativado automaticamente!"),
    4: ("Por que palavras inteiras não bastam (Pedaços de letras)", "👇 Veja o salto no Recall — o Preset 3 (pedaços de 2–4 letras) foi ativado!"),
    5: ("Sua vez: controle o Limiar (Threshold) ao vivo!", "👇 Arraste o controle de Limiar logo abaixo e observe o gráfico e os cartões"),
    6: ("Abrindo a 'caixa-preta': por que o modelo decidiu assim?", "👇 Role até o bloco destacado acima de 'Olhando por dentro' e 'Testador Ao Vivo'"),
}


def tour_go(step: int) -> None:
    step = max(0, min(TOUR_TOTAL_STEPS, int(step)))
    st.session_state.tour_step = step
    if step in (1, 2):
        apply_preset(1)
    elif step == 3:
        apply_preset(2)
    elif step in (4, 5, 6):
        apply_preset(3)


def start_tour() -> None:
    st.session_state.tour_q1 = None
    tour_go(1)


def end_tour() -> None:
    st.session_state.tour_step = 0


def render_tour_spotlight(
    step: int,
    badge: str,
    title: str,
    body_html: str,
    concept_html: str,
    mission_html: str = "",
) -> None:
    mission_block = f'<div class="tour-mission">{mission_html}</div>' if mission_html else ""
    st.markdown(
        '<div class="tour-spot">'
        f'<div class="tour-head"><span class="tour-badge">{badge}</span>'
        f'<span class="tour-step-pill">Passo {step} de {TOUR_TOTAL_STEPS}</span></div>'
        f'<div class="tour-title">{title}</div>'
        f'<div class="tour-body">{body_html}</div>'
        f'<div class="tour-concept">{concept_html}</div>'
        + mission_block
        + '</div>',
        unsafe_allow_html=True,
    )


def apply_form() -> None:
    n_min = int(st.session_state.f_ngram_min)
    n_max = max(n_min, int(st.session_state.f_ngram_max))
    st.session_state.f_ngram_max = n_max
    st.session_state.applied = {
        "sample_size": int(st.session_state.f_sample_size),
        "clean_url": bool(st.session_state.f_clean_url),
        "dedup": bool(st.session_state.f_dedup),
        "stratify": bool(st.session_state.f_stratify),
        "test_size": float(st.session_state.f_test_size),
        "seed": int(st.session_state.f_seed),
        "analyzer": str(st.session_state.f_analyzer),
        "ngram_min": n_min,
        "ngram_max": n_max,
        "max_features": int(st.session_state.f_max_features),
        "sublinear_tf": bool(st.session_state.f_sublinear_tf),
        "balanced": bool(st.session_state.f_balanced),
        "c_val": float(st.session_state.f_c_val),
    }


def apply_preset(n: int) -> None:
    cfg = dict(st.session_state.applied)
    cfg.update({
        "clean_url": True,
        "dedup": True,
        "stratify": True,
        "sublinear_tf": True,
        "c_val": 1.0,
    })
    st.session_state.threshold = 0.50
    if n == 1:
        cfg.update({"analyzer": "word", "ngram_min": 1, "ngram_max": 1, "balanced": False})
    elif n == 2:
        cfg.update({"analyzer": "word", "ngram_min": 1, "ngram_max": 1, "balanced": True})
    elif n == 3:
        cfg.update({"analyzer": "char", "ngram_min": 2, "ngram_max": 4, "balanced": True})
    st.session_state.applied = cfg
    sync_form_widgets(cfg)


@st.dialog("📘 Guia de Estudo — Demo 1: URLs Maliciosas com ML", width="large")
def show_study_guide() -> None:
    tab_flow, tab_sim, tab_quiz = st.tabs([
        "📖 História & Conceitos do Zero",
        "🎛️ Como usar o Simulador",
        "🧠 Teste seu entendimento",
    ])

    with tab_flow:
        st.markdown(
            """
            ### 1. O problema real que estamos resolvendo (sem complicar!)
            Imagine o dia a dia de uma equipe de segurança (SOC): milhares de endereços da internet (**URLs**) chegam todos os dias por e-mail, SMS, WhatsApp e proxies corporativos. A pergunta é simples: **esse link é legítimo ou é um golpe/phishing?**

            No passado, analistas escreviam regras manuais fixas (*"se o link tiver a palavra `banco` e terminar em `.ru`, bloqueie"*). O problema é que atacantes mudam o disfarce a cada hora (`paypa1`, `b4nco`, domínios novos).
            É aí que entra o **Machine Learning (Aprendizado de Máquina)**: em vez de programar milhares de regras na mão, mostramos ao computador **centenas de milhares de links já classificados** ("este era golpe", "este era seguro") e deixamos o algoritmo descobrir sozinho os padrões estatísticos que diferenciam um do outro.

            ---

            ### 2. O que acontece nos bastidores em 4 passos simples
            Quando você abre esta página, o simulador roda um pipeline completo de ponta a ponta usando a base pública **Kaggle URL Dataset** (~406 mil links únicos, sendo ~15% maliciosos e ~85% legítimos — por padrão usamos uma amostra rápida de **50 mil links** para responder em ~2 segundos):

            1. **Limpeza dos dados:** deixamos tudo em letras minúsculas, removemos `http://`, `https://` e `www.` e apagamos links repetidos (**duplicatas**).
               - *Por que tirar `https://`?* Porque hoje a maioria dos phishings também usa cadeado HTTPS gratuito! Se deixarmos o protocolo, o modelo pode criar o atalho falso *"tem `https://` = seguro"* (na Demo 2 veremos um caso real onde 100% dos sites legítimos têm `https://` contra 48,7% dos golpes).
               - *Por que tirar duplicatas?* Para impedir que o mesmo link apareça no material de estudo e na prova final — isso seria o modelo **"colar na prova"** (*data leakage*).
            2. **Divisão Treino × Teste (regra 80% / 20%):** separamos a base em dois grupos. O modelo **estuda** em 80% dos links (vendo o gabarito) e depois faz uma **prova final** nos 20% que nunca viu. Só a nota na prova final vale!
            3. **Transformar texto em números (TF-IDF):** computadores não entendem letras diretamente — só fazem contas. O **TF-IDF** conta quais palavras (ou pedaços de letras) aparecem em cada URL e dá peso maior para termos raros e característicos (como `/wp-admin` ou `.exe`) e peso menor para coisas comuns demais (como `.com`).
            4. **Balança de decisão (Regressão Logística + Limiar):** o algoritmo funciona como uma **balança transparente**. Cada pedaço da URL ganha um peso: pesos **positivos** empurram para *malicioso*; pesos **negativos** empurram para *legítimo*. Somando tudo, o modelo devolve um **risco de 0% a 100%**. Se passar da nota de corte (**Limiar / Threshold**), o sistema bloqueia!

            ---

            ### 3. Dicionário de bolso (nenhum jargão sem explicação!)
            - **Dataset e Rótulo (*label*):** o *dataset* é a planilha de exemplos históricos; o *rótulo* é a coluna do gabarito (`1 = malicioso`, `0 = legítimo`).
            - **Baseline preguiçoso (a régua mínima):** *baseline* é o chute mais bobo possível, usado só para comparar se o modelo realmente aprendeu algo. Como ~85% dos links são normais, um programa preguiçoso que responde **"é seguro" para 100% dos links** já tira **~85% de Acurácia** — sem pegar um único ataque!
            - **Acurácia (a armadilha!):** percentual de acertos totais (normais + ataques misturados). Em segurança, quase sempre engana porque a maioria do tráfego é legítima.
            - **Falso Negativo (FN — "Passaram"):** um **ataque real** que o modelo liberou por engano. *Analogia: o ladrão entrou na casa e o alarme não tocou.*
            - **Falso Positivo (FP — "Falsos"):** um **site legítimo** que o modelo bloqueou por engano. *Analogia: o alarme disparou à toa com o vento e acordou o analista do SOC.*
            - **Recall (taxa de detecção — prioridade em segurança):** responde *"de todos os ataques reais que existiam na prova, quantos % o alarme conseguiu pegar?"*. Quanto menor o FN, maior o Recall.
            - **Precision (qualidade dos alertas no SOC):** responde *"de todos os alarmes que tocaram, quantos % eram ataque de verdade?"*. Quanto menos FP, maior a Precision.
            - **F1-Score:** uma nota única que combina Precision e Recall (*média harmônica*). Ela despenca para perto de zero se **qualquer um dos dois** estiver ruim — evita mascarar um problema.
            - **N-gramas (`word` vs `char 2–4`):** o jeito como quebramos o texto da URL.
              - `word` lê **palavras inteiras** — falha quando o golpista troca letras (`paypa1`, `amaz0n`), porque essas palavras não existem no dicionário.
              - `char` (2 a 4) fatia a URL em **pedaços curtos de 2 a 4 letras** (`pa`, `ay`, `pa1`, `ogin`, `/wp-`), reconhecendo disfarces mesmo em palavras inventadas!
            - **`class_weight="balanced"` (pesos balanceados):** como só ~15% dos links são ataques, ligando essa opção avisamos ao algoritmo durante o treino: *"errar um ataque dói ~5,5 vezes mais do que errar um site normal"*.
            - **Limiar (*Threshold*):** a nota de corte (0,05 a 0,99) usada para decidir entre **Liberar** e **Bloquear**. Abaixar o limiar pega mais ataques (+Recall), mas traz mais alarmes falsos (+FP) — esse cabo de guerra é o famoso **trade-off** de segurança!
            """
        )

    with tab_sim:
        st.markdown(
            """
            ### 🎛️ Como aproveitar 100% deste simulador
            > 💡 **Dica de ouro:** se você quer ser guiado passo a passo na própria tela (com destaque visual em cada gráfico e explicação ao vivo), feche esta janela e clique no botão verde **`🧭 Tour Guiado (Passo a Passo)`** no topo da página!

            Aqui está o mapa completo de cada bloco da tela para quando você quiser explorar por conta própria:

            #### 1. Os 3 Presets (cenários prontos da aula)
            - **Preset 1 — Base (palavras):** é o ponto de partida simples (lê palavras inteiras, sem dar peso extra aos ataques). Serve para você enxergar a **armadilha da Acurácia**: nota bonita (~94%), mas centenas de ataques passando direto!
            - **Preset 2 — + Balanceado (A):** liga `class_weight="balanced"`. Observe o **Recall** dar um salto enorme e os **FN** caírem — mas repare que os **FP** (alarmes falsos) sobem junto.
            - **Preset 3 — + N-gramas 2–4 chars (A+B):** troca palavras inteiras por pedaços de 2 a 4 letras. Veja o **Recall** ultrapassar **90%** (na base completa do notebook chega a 95,3%!).

            #### 2. Painel `⚙️ Personalizar Parâmetros` (para experimentar além da aula)
            Você pode alterar várias opções de uma vez — o modelo só retreina quando você clicar em **`🚀 Treinar com estes parâmetros`**:
            - **Tamanho da amostra (20k a 150k):** mais URLs = resultado mais próximo da base completa (406k), levando alguns segundos extras. *(Em 150k você já vê termos históricos como `'2015'` e `'mysp'` nos pesos!)*
            - **Padronizar URL:** desmarque se quiser testar o impacto de deixar `http://`, `https://` e `www.`.
            - **Remover URLs duplicadas:** faça o experimento! Desmarque essa caixa e treine — veja a nota subir artificialmente porque URLs idênticas caíram no treino e no teste ("cola na prova")!
            - **Analisador (`word` / `char` / `char_wb`) e N-gram mín/máx:** define se o texto é fatiado em palavras ou em blocos de letras (`char_wb` fatia letras apenas dentro das bordas de cada palavra).
            - **Vocabulário máximo:** quantos pedaços diferentes o TF-IDF pode memorizar (ex.: 80 mil).
            - **Regularização (`C`):** controla o quanto o modelo pode dar pesos extremos. `C` menor = modelo mais conservador; `C` maior = ajusta mais forte aos dados de treino.

            #### 3. Controle deslizante de Limiar (*Threshold*) em Tempo Real
            Arraste para a esquerda (ex.: `0.20`) para deixar o bloqueio mais rigoroso, ou para a direita (ex.: `0.85`) para só bloquear quando o modelo tiver quase certeza absoluta. **Atualiza instantaneamente sem retreinar!**

            #### 4. Gráficos e Tabelas da Tela
            - **6 Cartões (KPIs):** resumo instantâneo de Acurácia, Recall, Precision, F1-Score, FN (ataques perdidos) e FP (alarmes falsos).
            - **Matriz de Confusão (esquerda):** mostra os 4 quadrados (acertos e erros separados por tipo).
            - **Curva Trade-off por Limiar (direita):** mostra como a linha verde (**Recall**) e a linha azul (**Precision**) se cruzam conforme você move a linha tracejada amarela (**Limiar**).
            - **Olhando por dentro (Pesos):** revela literalmente o que o modelo aprendeu — quais pedaços de texto mais empurram para *Malicioso* e para *Legítimo*.
            - **Testador Ao Vivo:** digite qualquer link real ou inventado! O simulador mostra a nota de risco, os pedaços gerados (`tokens`) e exatamente quais pedaços empurraram a balança para cada lado (coluna `contrib`, na escala matemática *log-odds*).
            - **Histórico de Experimentos:** grava automaticamente cada configuração que você testou na sessão para comparar lado a lado!
            """
        )

    with tab_quiz:
        st.markdown("### 🧠 Teste seu entendimento *(marque uma alternativa para ver o feedback na hora)*")
        quiz_items = [
            {
                "pergunta": "Se apenas ~15% das URLs são maliciosas e um modelo 'preguiçoso' responde 'legítimo' para 100% dos links, quais serão sua Acurácia e seu Recall?",
                "opcoes": [
                    "Acurácia ~85% e Recall 0%",
                    "Acurácia ~15% e Recall 85%",
                    "Acurácia ~85% e Recall 85%",
                    "Acurácia 0% e Recall 0%",
                ],
                "correta": "Acurácia ~85% e Recall 0%",
                "explicacao": "Ele acerta todas as ~85% legítimas (daí ~85% de acurácia), mas não pega nenhum ataque real (Recall = 0% e 0 alertas emitidos). Por isso acurácia sozinha engana em segurança!",
            },
            {
                "pergunta": "Por que fatiar a URL em pedaços de 2 a 4 letras ('char') funciona melhor do que ler palavras inteiras ('word')?",
                "opcoes": [
                    "Porque o treino fica sempre mais rápido e usa menos memória",
                    "Porque captura pedaços suspeitos mesmo em palavras inventadas, como 'pa1'/'ypa1' (de 'paypa1'), 'ogin' e '/wp-'",
                    "Porque elimina completamente os alarmes falsos (FP)",
                ],
                "correta": "Porque captura pedaços suspeitos mesmo em palavras inventadas, como 'pa1'/'ypa1' (de 'paypa1'), 'ogin' e '/wp-'",
                "explicacao": "Atacantes inventam variações fora do dicionário como 'paypa1' ou 'amaz0n'. Palavras inteiras não reconhecem isso, mas n-gramas de 2 a 4 caracteres enxergam os subpedaços suspeitos.",
            },
            {
                "pergunta": "O que normalmente acontece quando ativamos class_weight='balanced' ou baixamos o limiar (threshold)?",
                "opcoes": [
                    "Sobe o Recall (pegamos mais ataques) e diminuem os alarmes falsos (FP)",
                    "Sobe o Recall (pegamos mais ataques), mas aumentam os alarmes falsos (FP)",
                    "Cai o Recall e aumentam os ataques perdidos (FN)",
                ],
                "correta": "Sobe o Recall (pegamos mais ataques), mas aumentam os alarmes falsos (FP)",
                "explicacao": "Como malicioso é a classe minoritária (~15%), dar peso maior a ela (ou baixar a nota de corte) deixa o alarme mais sensível: pega mais invasões, mas gera mais falsos positivos para o SOC.",
            },
            {
                "pergunta": "Por que a limpeza da Demo 1 remove ~13,6 mil URLs duplicadas ANTES de separar treino (80%) e teste (20%)?",
                "opcoes": [
                    "Apenas para economizar espaço em disco no arquivo CSV",
                    "Para evitar que a mesma URL caia no treino e no teste ('colar na prova'), inflando a nota artificialmente",
                    "Porque a Regressão Logística dá erro de código se existir qualquer linha repetida",
                ],
                "correta": "Para evitar que a mesma URL caia no treino e no teste ('colar na prova'), inflando a nota artificialmente",
                "explicacao": "É o clássico vazamento de dados (data leakage): se o modelo vê no teste URLs idênticas às que memorizou no treino, as métricas parecem melhores do que o desempenho real. Você pode testar desligar 'Remover duplicatas' no painel!",
            },
            {
                "pergunta": "Por que a função limpar_url remove 'http://', 'https://' e 'www.' antes de treinar o modelo?",
                "opcoes": [
                    "Porque modelos de Machine Learning não aceitam o caractere ':'",
                    "Para evitar que o modelo aprenda atalhos artificiais da coleta (como achar que todo 'https://' é seguro)",
                    "Porque sites de phishing nunca usam 'https://'",
                ],
                "correta": "Para evitar que o modelo aprenda atalhos artificiais da coleta (como achar que todo 'https://' é seguro)",
                "explicacao": "Na internet real, a maioria dos phishings hoje usa HTTPS gratuito! Na base PhiUSIIL (Demo 2), 100% das URLs legítimas têm 'https://' contra 48,7% das de phishing — sem remover o protocolo, o modelo trapaceia olhando só o cadeado.",
            },
            {
                "pergunta": "Na base completa (ou com amostra de 150k URLs), aparecem termos como '2015' como malicioso e 'mysp' (MySpace) como legítimo. O que isso denuncia?",
                "opcoes": [
                    "Que o modelo generaliza perfeitamente para ataques de qualquer ano",
                    "Que o modelo decorou artefatos da época em que a base foi coletada (viés temporal)",
                    "Que o TF-IDF inverteu os rótulos de treino e teste",
                ],
                "correta": "Que o modelo decorou artefatos da época em que a base foi coletada (viés temporal)",
                "explicacao": "Ele aprendeu o 'sotaque' da internet de 2015 — contra phishings de plataformas atuais, tende a perder força (o que colocamos à prova na Demo 2!).",
            },
        ]

        acertos = 0
        respondidas = 0
        for idx, q in enumerate(quiz_items, 1):
            choice = st.radio(
                f"**{idx}. {q['pergunta']}**",
                options=q["opcoes"],
                index=None,
                key=f"d1_quiz_{idx}",
            )
            if choice is not None:
                respondidas += 1
                if choice == q["correta"]:
                    acertos += 1
                    st.success(f"**✅ Correto!** {q['explicacao']}")
                else:
                    st.error(f"**❌ Quase lá!** Resposta certa: **{q['correta']}**. {q['explicacao']}")

        if respondidas > 0:
            st.info(f"**Seu placar até agora:** {acertos} de {respondidas} respondidas corretas (total: {len(quiz_items)} perguntas).")
        else:
            st.info(
                "**Para levar da Demo 1:** acurácia engana · olhe Recall, Precision e Matriz de Confusão · "
                "melhorar um detector é escolher qual erro custa mais caro."
            )


def render_app() -> None:
    st.set_page_config(
        page_title="Demo 1 — Detector de URLs Maliciosas",
        page_icon="🛡️",
        layout="wide",
    )
    init_state()

    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; padding-bottom: 2rem; }
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(6, minmax(0, 1fr));
            gap: 10px;
            margin: 8px 0 14px;
        }
        @media (max-width: 1024px) {
            .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
        }
        @media (max-width: 640px) {
            .block-container { padding-top: 1.2rem; padding-left: 0.9rem; padding-right: 0.9rem; }
            .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
        }
        .kpi-card {
            background: #161b26;
            border: 1px solid #2b354b;
            border-radius: 10px;
            padding: 10px 12px;
        }
        .kpi-lbl {
            font-size: 0.74rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            font-weight: 600;
        }
        .kpi-val {
            font-size: 1.55rem;
            font-weight: 700;
            line-height: 1.2;
            margin: 3px 0 2px;
            font-variant-numeric: tabular-nums;
            color: #f8fafc;
        }
        .kpi-val.accent { color: #38bdf8; }
        .kpi-val.good { color: #4ade80; }
        .kpi-val.bad { color: #fb7185; }
        .kpi-val.warn { color: #fbbf24; }
        .kpi-sub {
            font-size: 0.73rem;
            color: #94a3b8;
            line-height: 1.25;
        }
        .gloss-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 8px;
            margin: 6px 0 12px;
        }
        @media (max-width: 1024px) {
            .gloss-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        @media (max-width: 520px) {
            .gloss-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }
        }
        .gloss-card {
            background: #131b2e;
            border: 1px solid #263554;
            border-radius: 9px;
            padding: 8px 10px;
            font-size: 0.78rem;
            line-height: 1.32;
            color: #cbd5e1;
        }
        .gloss-card strong {
            color: #38bdf8;
            display: block;
            margin-bottom: 2px;
            font-size: 0.8rem;
        }
        [class*="st-key-btn_guide"] button {
            background: #172a46 !important;
            border-color: #38bdf8 !important;
            color: #e0f2fe !important;
        }
        [class*="st-key-btn_guide"] button:hover {
            background: #1e3a5f !important;
            border-color: #7dd3fc !important;
        }
        [class*="st-key-btn_tour"] button {
            background: #0f3a36 !important;
            border-color: #2dd4bf !important;
            color: #ccfbf1 !important;
            font-weight: 600 !important;
        }
        [class*="st-key-btn_tour"] button:hover {
            background: #134e4a !important;
            border-color: #5eead4 !important;
        }
        .tour-bar {
            background: linear-gradient(135deg, #0d2b2e 0%, #102542 100%);
            border: 1.5px solid #2dd4bf;
            border-radius: 12px;
            padding: 12px 15px;
            margin: 8px 0 10px;
        }
        .tour-bar-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
            margin-bottom: 6px;
        }
        .tour-bar-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: #f0fdfa;
        }
        .tour-bar-cue {
            font-size: 0.84rem;
            color: #99f6e4;
            margin-top: 4px;
        }
        .tour-progress-bg {
            height: 6px;
            background: #1e293b;
            border-radius: 999px;
            overflow: hidden;
            margin-top: 6px;
        }
        .tour-progress-fg {
            height: 100%;
            background: linear-gradient(90deg, #2dd4bf, #38bdf8);
            border-radius: 999px;
        }
        .tour-spot {
            background: linear-gradient(180deg, #102a3c 0%, #111c30 100%);
            border: 2px solid #2dd4bf;
            box-shadow: 0 0 0 3px rgba(45, 212, 191, 0.14);
            border-radius: 12px;
            padding: 13px 16px;
            margin: 10px 0 12px;
        }
        .tour-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
            margin-bottom: 6px;
        }
        .tour-badge {
            background: #0f3a36;
            border: 1px solid #2dd4bf;
            color: #99f6e4;
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            padding: 3px 9px;
            border-radius: 999px;
        }
        .tour-step-pill {
            font-size: 0.76rem;
            color: #7dd3fc;
            font-weight: 600;
        }
        .tour-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #f8fafc;
            margin-bottom: 6px;
        }
        .tour-body {
            font-size: 0.89rem;
            line-height: 1.5;
            color: #e2e8f0;
            margin-bottom: 8px;
        }
        .tour-concept {
            background: rgba(56, 189, 248, 0.10);
            border-left: 3px solid #38bdf8;
            border-radius: 6px;
            padding: 8px 11px;
            font-size: 0.85rem;
            line-height: 1.48;
            color: #e0f2fe;
        }
        .tour-mission {
            background: rgba(74, 222, 128, 0.10);
            border-left: 3px solid #4ade80;
            border-radius: 6px;
            padding: 8px 11px;
            margin-top: 8px;
            font-size: 0.86rem;
            line-height: 1.48;
            color: #dcfce7;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("🛡️ Lab Interativo — Demo 1: Detector de URLs Maliciosas")
    st.caption(
        "Material complementar de estudo baseado na **Aula 1 — AI & Robotics Trends** (MBA Cyber Security — FIAP), "
        "do **Prof. Dr. Ahirton Lopes** "
        "([repositório original](https://github.com/ahirtonlopes/AI-and-Robotics-Trends) · "
        "[notebook Demo 1](https://github.com/ahirtonlopes/AI-and-Robotics-Trends/blob/main/Notebooks/Demo1_URL_Phishing_Classifier.ipynb)). "
        "Novo no assunto? Comece pelo **`🧭 Tour Guiado`** abaixo!"
    )

    # Detecta qual preset corresponde aos parâmetros aplicados atualmente
    ap = st.session_state.applied
    cur_cfg = (
        ap["analyzer"],
        int(ap["ngram_min"]),
        int(ap["ngram_max"]),
        bool(ap["balanced"]),
        bool(ap["clean_url"]),
        bool(ap["dedup"]),
    )
    active_preset = None
    if cur_cfg == ("word", 1, 1, False, True, True):
        active_preset = 1
    elif cur_cfg == ("word", 1, 1, True, True, True):
        active_preset = 2
    elif cur_cfg == ("char", 2, 4, True, True, True):
        active_preset = 3

    # Linha 1: Ferramentas de estudo (separadas dos Presets para não confundir!)
    tour_step = int(st.session_state.tour_step)
    s1, s2, s3 = st.columns([1.45, 1.35, 0.7])
    with s1:
        if tour_step == 0:
            st.button(
                "🧭 Tour Guiado (Comece aqui!)",
                key="btn_tour_start",
                use_container_width=True,
                on_click=start_tour,
                help="Roteiro interativo passo a passo: guia você por cada parte da página explicando tudo do zero!",
            )
        else:
            st.button(
                f"✖️ Encerrar Tour Guiado ({tour_step}/{TOUR_TOTAL_STEPS})",
                key="btn_tour_stop",
                use_container_width=True,
                on_click=end_tour,
                help="Sai do modo guiado e volta para exploração livre.",
            )
    with s2:
        if st.button(
            "📘 Guia de Estudo & Quiz",
            key="btn_guide_d1",
            use_container_width=True,
            help="Abre explicação completa do zero + manual do simulador + quiz de múltipla escolha.",
        ):
            show_study_guide()
    with s3:
        show_glossary = st.toggle("Glossário", key="toggle_glossary", value=False, help="Mostra um resumo rápido dos 8 termos principais.")

    # Linha 2: Cenários prontos (Presets da aula)
    p1, p2, p3 = st.columns(3)
    with p1:
        st.button(
            "Preset 1: Base (palavras)",
            key="btn_preset_1",
            use_container_width=True,
            type="primary" if active_preset == 1 else "secondary",
            on_click=apply_preset,
            args=(1,),
            help="Modelo inicial da Demo 1: palavras inteiras e sem balanceamento. Acurácia alta, mas deixa passar muitos ataques.",
        )
    with p2:
        st.button(
            "Preset 2: + Balanceado (A)",
            key="btn_preset_2",
            use_container_width=True,
            type="primary" if active_preset == 2 else "secondary",
            on_click=apply_preset,
            args=(2,),
            help="Ativa class_weight='balanced' para dar ~5,5x mais peso aos ataques durante o treino.",
        )
    with p3:
        st.button(
            "Preset 3: + N-gramas 2–4 chars (A+B)",
            key="btn_preset_3",
            use_container_width=True,
            type="primary" if active_preset == 3 else "secondary",
            on_click=apply_preset,
            args=(3,),
            help="Melhor modelo da Demo 1: quebra URLs em pedaços de 2 a 4 letras + pesos balanceados.",
        )

    # Barra de controle no topo quando o Tour Guiado está ativo
    if tour_step > 0:
        t_title, t_cue = TOUR_META[tour_step]
        pct = int(round((tour_step / TOUR_TOTAL_STEPS) * 100))
        st.markdown(
            '<div class="tour-bar">'
            f'<div class="tour-bar-top"><span class="tour-bar-title">🧭 Tour Guiado — Passo {tour_step} de {TOUR_TOTAL_STEPS}: {t_title}</span>'
            f'<span class="tour-step-pill">{pct}% concluído</span></div>'
            f'<div class="tour-bar-cue">{t_cue}</div>'
            f'<div class="tour-progress-bg"><div class="tour-progress-fg" style="width:{pct}%;"></div></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        tn1, tn2, tn3 = st.columns([1.0, 1.3, 0.9])
        with tn1:
            st.button(
                "⬅️ Passo anterior",
                key="btn_top_prev",
                use_container_width=True,
                disabled=(tour_step <= 1),
                on_click=tour_go,
                args=(tour_step - 1,),
            )
        with tn2:
            if tour_step < TOUR_TOTAL_STEPS:
                st.button(
                    f"Próximo passo ({tour_step + 1}/{TOUR_TOTAL_STEPS}) ➡️",
                    key="btn_top_next",
                    type="primary",
                    use_container_width=True,
                    on_click=tour_go,
                    args=(tour_step + 1,),
                )
            else:
                if st.button("🧠 Ir para o Quiz (Guia de Estudo)", key="btn_top_quiz", type="primary", use_container_width=True):
                    show_study_guide()
        with tn3:
            st.button("✖️ Sair do tour", key="btn_top_exit", use_container_width=True, on_click=end_tour)

    glossary_slot = st.empty()
    if show_glossary:
        glossary_slot.markdown(
            """
            <div class="gloss-grid">
              <div class="gloss-card"><strong>Acurácia</strong>% de acertos totais. Engana em base desbalanceada (dizer "legítimo" para tudo já dá ~85%).</div>
              <div class="gloss-card"><strong>Recall</strong>Dos ataques reais, quantos o alarme pegou. Métrica mais crítica em segurança.</div>
              <div class="gloss-card"><strong>Precision</strong>Dos alertas emitidos, quantos eram ataque real. Mede o ruído (falsos positivos) no SOC.</div>
              <div class="gloss-card"><strong>Limiar (Threshold)</strong>Nota de corte (0 a 1). Acima bloqueia; abaixo libera. Controla o trade-off Recall × FP.</div>
              <div class="gloss-card"><strong>Falso Negativo (FN)</strong>Ataque real liberado como legítimo (o alarme não tocou com o ladrão dentro).</div>
              <div class="gloss-card"><strong>Falso Positivo (FP)</strong>Site legítimo bloqueado por engano (alarme tocou à toa).</div>
              <div class="gloss-card"><strong>TF-IDF</strong>Converte texto da URL em números, dando peso maior a pedaços raros e distintivos.</div>
              <div class="gloss-card"><strong>Regressão Logística</strong>Modelo transparente que soma pesos de cada pedaço para calcular o risco (0–100%).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Painel de parâmetros em formulário: só retreina quando o usuário clicar em "Treinar"!
    with st.expander("⚙️ Personalizar Parâmetros (Dados, TF-IDF e Regressão Logística)", expanded=False):
        with st.form("params_form", border=False):
            col_d, col_v, col_m = st.columns(3)

            with col_d:
                st.markdown("**1. Dados & Pré-processamento**")
                f_sample_size = st.select_slider(
                    "Tamanho da amostra",
                    options=[20000, 50000, 100000, 150000],
                    key="f_sample_size",
                    format_func=lambda x: f"{x // 1000}k URLs",
                    help="Quantas URLs da base usar no treino+teste. 50k é rápido (~2s) e excelente para experimentar.",
                )
                f_clean_url = st.checkbox(
                    "Padronizar URL (http/https/www)",
                    key="f_clean_url",
                    help="Deixa tudo minúsculo e remove http://, https://, www. e barra final para evitar atalhos artificiais.",
                )
                f_dedup = st.checkbox(
                    "Remover URLs duplicadas",
                    key="f_dedup",
                    help="Evita que a mesma URL caia no treino e no teste ('colar na prova') inflando a nota.",
                )
                f_stratify = st.checkbox(
                    "Divisão estratificada",
                    key="f_stratify",
                    help="Mantém a mesma proporção (~15%) de URLs maliciosas no treino e no teste.",
                )
                f_test_size = st.slider(
                    "Proporção de teste",
                    0.10, 0.40, step=0.05, key="f_test_size",
                    help="Fatia escondida do modelo para a 'prova final' (padrão: 20%, regra 80/20).",
                )
                f_seed = st.number_input(
                    "Seed (semente aleatória)",
                    min_value=0, max_value=9999, step=1, key="f_seed",
                    help="Fixa o sorteio para que repetir o experimento dê sempre o mesmo resultado.",
                )

            with col_v:
                st.markdown("**2. Vetorização (TF-IDF)**")
                f_analyzer = st.selectbox(
                    "Analisador (como quebra a URL)",
                    options=["word", "char", "char_wb"],
                    key="f_analyzer",
                    help="'word' olha palavras inteiras; 'char' olha pedaços de letras pela URL toda (captura paypa1, amaz0n); 'char_wb' gera pedaços apenas dentro dos limites de cada palavra.",
                )
                c1, c2 = st.columns(2)
                f_ngram_min = c1.number_input(
                    "N-gram mín", min_value=1, max_value=5, key="f_ngram_min",
                    help="Menor tamanho de pedaço extraído (ex.: 2 em char gera pares de letras).",
                )
                f_ngram_max = c2.number_input(
                    "N-gram máx", min_value=1, max_value=5, key="f_ngram_max",
                    help="Maior tamanho de pedaço extraído (ex.: 2 a 4 cria blocos de 2, 3 e 4 letras).",
                )
                f_max_features = st.slider(
                    "Vocabulário máximo",
                    10000, 150000, step=10000, key="f_max_features",
                    help="Limite de pedaços/palavras diferentes memorizados pelo TF-IDF.",
                )
                f_sublinear_tf = st.checkbox(
                    "sublinear_tf (escala log)",
                    key="f_sublinear_tf",
                    help="Usa escala logarítmica na repetição de um mesmo pedaço dentro da URL.",
                )

            with col_m:
                st.markdown("**3. Regressão Logística**")
                f_balanced = st.checkbox(
                    'class_weight="balanced"',
                    key="f_balanced",
                    help="Faz errar um ataque (classe rara, ~15%) pesar ~5,5x mais no treino. Sobe o Recall, mas aumenta FP.",
                )
                f_c_val = st.slider(
                    "Regularização (C)",
                    0.1, 10.0, step=0.1, key="f_c_val",
                    help="Menor C = modelo mais conservador; maior C = ajusta mais forte aos dados de treino.",
                )

            st.form_submit_button(
                "🚀 Treinar com estes parâmetros",
                type="primary",
                use_container_width=True,
                on_click=apply_form,
            )

    # Usa sempre os parâmetros aplicados (do último Preset ou do botão "Treinar")
    cfg = st.session_state.applied
    sample_size = cfg["sample_size"]
    clean_url = cfg["clean_url"]
    dedup = cfg["dedup"]
    stratify = cfg["stratify"]
    test_size = cfg["test_size"]
    seed = cfg["seed"]
    analyzer = cfg["analyzer"]
    ngram_min = cfg["ngram_min"]
    ngram_max = cfg["ngram_max"]
    max_features = cfg["max_features"]
    sublinear_tf = cfg["sublinear_tf"]
    balanced = cfg["balanced"]
    c_val = cfg["c_val"]

    # Treina (com cache automático para parâmetros idênticos!)
    result = train_model_cached(
        sample_size=int(sample_size),
        clean_url=bool(clean_url),
        dedup=bool(dedup),
        test_size=float(test_size),
        stratify=bool(stratify),
        analyzer=str(analyzer),
        ngram_min=int(ngram_min),
        ngram_max=int(ngram_max),
        max_features=int(max_features),
        sublinear_tf=bool(sublinear_tf),
        balanced=bool(balanced),
        c_val=float(c_val),
        seed=int(seed),
    )

    ds = result["data_stats"]
    unique_after_dedup = ds["total_raw"] - ds["dups_removed"]
    st.info(
        f"**Pipeline:** {ds['total_raw']:,} URLs brutas → **{ds['dups_removed']:,}** duplicatas removidas "
        f"({unique_after_dedup:,} únicas) → amostra aleatória de **{ds['used_rows']:,}** URLs (**{ds['pct_malicious']:.1%}** maliciosas) → "
        f"treino **{ds['train_rows']:,}** / teste **{ds['test_rows']:,}** · "
        f"Vocabulário: **{result['vocab_size']:,}** features · Tempo: **{result['elapsed_sec']}s**"
    )

    # Spotlight do Passo 5 logo acima do controle de Limiar!
    if tour_step == 5:
        y_tmp = result["y_test"]
        p_tmp = result["probs_test"]
        m_tmp = compute_metrics(y_tmp, (p_tmp >= st.session_state.threshold).astype(int))
        moved = abs(float(st.session_state.threshold) - 0.50) >= 0.05
        if moved:
            mission_txt = (
                f"🎉 <strong>Olha que sensacional o que acabou de acontecer!</strong> Você puxou a nota de corte para <strong>{st.session_state.threshold:.2f}</strong> "
                f"(sem precisar retreinar o modelo!) e veja o efeito imediato: o <strong>Recall</strong> foi para <strong>{m_tmp['recall']:.1%}</strong> "
                f"(<strong>{m_tmp['fn']:,}</strong> ataques perdidos), enquanto os <strong>Alarmes Falsos (FP)</strong> foram para <strong>{m_tmp['fp']:,}</strong> "
                f"(<strong>Precision {m_tmp['precision']:.1%}</strong>). "
                "Agora pergunte a si mesmo: <em>no meu ambiente de trabalho, o que dói mais — esses ataques passando ou esses alarmes falsos?</em> "
                "Tente puxar para o lado oposto também para sentir o contraste!"
            )
        else:
            mission_txt = (
                "🎯 <strong>Agora é sua vez de sentir na pele!</strong> Arraste a bolinha do controle <strong>Limiar de Decisão</strong> logo abaixo primeiro para "
                "<strong>0.20</strong> (alarme super sensível) e depois para <strong>0.85</strong> (só bloqueia com quase certeza). "
                "Enquanto arrasta, olhe a <strong>linha tracejada amarela</strong> andar no gráfico da direita e os cartões <strong>Passaram (FN)</strong> e <strong>Falsos (FP)</strong> mudarem na hora!"
            )
        render_tour_spotlight(
            step=5,
            badge="👇 Sua vez — mexa no controle logo abaixo",
            title="Sabe o tal do 'Limiar (Threshold)'? Veja ele ao vivo no gráfico!",
            body_html=(
                "Para cada URL, o modelo não responde direto 'é golpe' ou 'é seguro' — ele devolve uma <strong>nota de risco de 0% a 100%</strong>. "
                "O <strong>Limiar (Threshold)</strong> é a nota de corte que <em>você</em> escolhe (o padrão é <code>0.50</code> = 50%): acima dela o sistema bloqueia; abaixo, libera.<br><br>"
                "<strong>Como ler o gráfico da direita (Trade-off por Limiar) com olhos de especialista:</strong><br>"
                "• A <strong>linha verde (Recall)</strong> mostra quantos % dos ataques pegamos — quanto mais você vai para a <strong>esquerda</strong> (limiar baixo), mais alta ela sobe!<br>"
                "• A <strong>linha azul (Precision)</strong> mostra quantos % dos alertas eram ataque de verdade — quando você vai para a esquerda, ela <strong>cai</strong> (mais alarmes falsos no SOC); quando vai para a <strong>direita</strong>, ela sobe perto de 100%, mas a verde despenca!"
            ),
            concept_html=(
                "<strong>💡 O que você percebe aqui:</strong> escolher o limiar não é uma conta puramente matemática — é uma <strong>decisão de risco do negócio</strong>! "
                "Um banco protegendo Pix/transferências puxa o limiar mais para a esquerda (prefere revisar um alarme falso a perder dinheiro). "
                "Já um filtro de e-mail para milhões de clientes puxa mais para a direita (não pode bloquear o e-mail legítimo de todo mundo)."
            ),
            mission_html=mission_txt,
        )

    # Controle de limiar em tempo real (sem retreinar!)
    threshold = st.slider(
        "Limiar de Decisão (Threshold) em Tempo Real — arraste sem retreinar!",
        min_value=0.05, max_value=0.99, step=0.01, key="threshold",
        help="Nota de corte de 0 a 1: acima dela o sistema bloqueia a URL. Menor = pega mais ataques (+Recall) e gera mais alarmes falsos (+FP).",
    )

    y_test = result["y_test"]
    probs_test = result["probs_test"]
    m = compute_metrics(y_test, (probs_test >= threshold).astype(int))
    base = result["baseline"]

    # Registra no histórico da sessão quando mudar configuração de treino ou limiar
    sig = (sample_size, clean_url, dedup, stratify, test_size, seed, analyzer, ngram_min, ngram_max, max_features, sublinear_tf, balanced, c_val, round(threshold, 2))
    if st.session_state.last_sig != sig:
        st.session_state.last_sig = sig
        flags = []
        if not dedup:
            flags.append("sem dedup")
        if not clean_url:
            flags.append("sem limpeza")
        flag_txt = (" · " + ", ".join(flags)) if flags else ""
        st.session_state.history.insert(0, {
            "Config": f"{analyzer} ({ngram_min}-{ngram_max}) · {'bal' if balanced else 'padrão'} · {sample_size//1000}k{flag_txt}",
            "Limiar": f"{threshold:.2f}",
            "Acur.": f"{m['accuracy']:.1%}",
            "Recall": f"{m['recall']:.1%}",
            "Prec.": f"{m['precision']:.1%}",
            "FN": m["fn"],
            "FP": m["fp"],
        })
        st.session_state.history = st.session_state.history[:12]

    # Spotlights dos Passos 1, 3 e 4 logo acima dos 6 KPIs!
    if tour_step == 1:
        render_tour_spotlight(
            step=1,
            badge="👇 Olhe os 6 cartões logo abaixo",
            title="Olha que interessante: por que 94% de Acurácia aqui é uma armadilha?",
            body_html=(
                f"Acabamos de carregar o <strong>Preset 1</strong> — o modelo mais simples possível, que lê só palavras inteiras da URL. "
                f"Olhe para o 1º cartão abaixo: <strong>Acurácia de {m['accuracy']:.1%}</strong>. Para quem nunca viu ML, parece nota 9,4 na faculdade, né?<br><br>"
                f"<strong>Agora veja o que uma mente de segurança enxerga na hora:</strong> nesta prova final temos <strong>{m['total_legit']:,} links normais (~85%)</strong> e "
                f"<strong>{m['total_attacks']:,} links maliciosos (~15%)</strong>. Pense comigo: se eu colocasse um programa totalmente preguiçoso que <em>nunca</em> bloqueasse nada "
                f"(respondesse 'seguro' para 100% dos links), quantos % ele acertaria só no chute? Exatamente <strong>{base['accuracy']:.1%}</strong>! "
                f"É por isso que o cartão vermelho (<strong>PASSARAM — FN</strong>) acende o alerta: <strong>{m['fn']:,} ataques reais passaram pela porta da frente</strong> — "
                f"quase 1 em cada 3 ataques escapou, deixando o <strong>Recall</strong> em apenas <strong>{m['recall']:.1%}</strong>!"
            ),
            concept_html=(
                f"<strong>💡 Traduzindo os 4 nomes que apareceram nos cartões:</strong><br>"
                f"• <strong>Baseline preguiçoso ({base['accuracy']:.1%}):</strong> é a régua mínima — o quanto um chute bobo já acertaria sem nenhuma inteligência.<br>"
                f"• <strong>Acurácia ({m['accuracy']:.1%}):</strong> junta todos os acertos num balaio só (por isso a maioria legítima mascara os ataques perdidos).<br>"
                f"• <strong>Falso Negativo — FN ({m['fn']:,}):</strong> ataque real que o sistema liberou por engano (o ladrão entrou e o alarme não tocou).<br>"
                f"• <strong>Recall ({m['recall']:.1%}):</strong> dos {m['total_attacks']:,} ataques reais que existiam, quantos % conseguimos pegar ({m['tp']:,} ÷ {m['total_attacks']:,})."
            ),
            mission_html=(
                "🤔 <strong>Pausa rápida de reflexão:</strong> olhando esses números agora, se um fornecedor te vendesse esse modelo dizendo 'tem 94% de acurácia!', você colocaria em produção?"
            ),
        )
        q1_ans = st.radio(
            "Sua resposta rápida (Passo 1):",
            options=[
                "Sim — 94% de acurácia já é excelente",
                "Não — o Recall está baixo e centenas de ataques reais estão passando direto (FN)",
            ],
            index=None,
            key="tour_q1",
            horizontal=False,
        )
        if q1_ans is not None:
            if q1_ans.startswith("Não"):
                st.success("✅ **Perfeito! Você já está pensando como especialista em segurança!** Nunca aprove um detector olhando só Acurácia. Clique em **Próximo passo (2/6) ➡️** lá em cima para aprender a ler a Matriz de Confusão!")
            else:
                st.error(f"❌ **Pegadinha clássica!** Apesar dos {m['accuracy']:.1%} de acurácia, **{m['fn']:,} ataques reais passaram sem bloqueio** (Recall de apenas {m['recall']:.1%}). Em segurança, Acurácia sozinha esconde os ataques perdidos — clique em **Próximo passo (2/6) ➡️** para ver isso desenhado na Matriz de Confusão!")
    elif tour_step == 3:
        render_tour_spotlight(
            step=3,
            badge="👇 Compare os 6 cartões agora (Preset 2 ativo)",
            title="Por que o modelo ignorou tantos ataques — e como consertar isso?",
            body_html=(
                "<strong>Pense como o algoritmo estava 'pensando' antes:</strong> na base de estudo, para cada 1 link malicioso existem quase <strong>6 links normais</strong> (85% vs 15%). "
                "Na matemática padrão, errar um site normal e deixar passar um golpe têm a <strong>mesma multa (peso 1)</strong>. Então, na dúvida, o algoritmo prefere chutar 'normal'!<br><br>"
                f"<strong>Veja o que fizemos automaticamente no Preset 2 (+ Balanceado):</strong> ligamos <code>class_weight='balanced'</code>. "
                f"Em português claro, avisamos ao treino: <em>'cada ataque perdido vai te custar ~5,5 vezes mais caro do que um alarme falso!'</em><br><br>"
                f"<strong>Olhe o resultado nos cartões logo abaixo:</strong> o <strong>Recall disparou para {m['recall']:.1%}</strong> e os ataques perdidos (<strong>FN</strong>) caíram pela metade (para <strong>{m['fn']:,}</strong>)! "
                f"<strong>Só que repara no efeito colateral</strong> no cartão amarelo (<strong>Falsos — FP</strong>): os alarmes falsos subiram para <strong>{m['fp']:,}</strong> sites legítimos bloqueados por engano, "
                f"derrubando a <strong>Precision</strong> para <strong>{m['precision']:.1%}</strong>."
            ),
            concept_html=(
                "<strong>💡 Agora você consegue perceber na prática:</strong><br>"
                "• <strong>Precision</strong> mede a saúde da fila do SOC: de todos os alertas que dispararam, quantos % eram ataque de verdade.<br>"
                "• <strong>Trade-off (cabo de guerra):</strong> deixar o alarme mais sensível pega mais invasões (+Recall), mas faz o alarme tocar mais vezes à toa (+FP). "
                "No próximo passo, vamos melhorar o jeito como o computador <em>lê</em> a URL para subir ainda mais o Recall!"
            ),
        )
    elif tour_step == 4:
        render_tour_spotlight(
            step=4,
            badge="👇 Veja o salto nos cartões (Preset 3 ativo)",
            title="Por que fatiar a URL em pedaços de letras muda completamente o jogo?",
            body_html=(
                "Até o Passo 3, o modelo lia cada link igual a um dicionário escolar: separando <strong>palavras inteiras</strong> (<code>word</code>). "
                "Pense comigo: o que acontece quando um atacante registra <code>paypa1-secure-login.com</code> (trocando a letra <code>l</code> pelo número <code>1</code>)? "
                "Para o modelo de palavras inteiras, <code>'paypa1'</code> simplesmente <strong>não existe no dicionário dele</strong> — o truque passa batido!<br><br>"
                f"<strong>Agora veja o que o Preset 3 (+ N-gramas 2–4 chars) fez:</strong> em vez de palavras inteiras, fatiou o link em <strong>bloquinhos de 2, 3 e 4 letras seguidas</strong> "
                f"(<code>'pa'</code>, <code>'ay'</code>, <code>'pa1'</code>, <code>'ypa1'</code>, <code>'ogin'</code>, <code>'/wp-'</code>). "
                f"Mesmo que o golpista invente uma palavra nova hoje de manhã, os <strong>pedaços</strong> dela denunciam o padrão de phishing!<br><br>"
                f"<strong>Olhe o resultado nos cartões abaixo:</strong> o <strong>Recall saltou para {m['recall']:.1%}</strong> ({m['tp']:,} de {m['total_attacks']:,} ataques pegos!) — "
                f"e repare que até a <strong>Acurácia ({m['accuracy']:.1%})</strong> e o <strong>F1-Score ({m['f1']:.1%})</strong> subiram juntos!"
            ),
            concept_html=(
                "<strong>💡 Traduzindo TF-IDF e N-gramas sem mistério:</strong><br>"
                "• Computadores só fazem contas — o <strong>TF-IDF</strong> transforma os pedaços de texto em números, dando mais peso a pedaços raros e suspeitos (<code>.exe</code>, <code>/wp-</code>) do que a coisas que todo site tem (<code>.com</code>).<br>"
                "• <strong>N-grama de caracteres (2–4):</strong> é só o nome técnico para 'fatiar o texto em blocos de 2 a 4 letras'.<br>"
                "• <strong>F1-Score:</strong> é uma nota de equilíbrio entre Precision e Recall — ela só fica alta quando os dois vão bem juntos."
            ),
        )

    # KPIs principais em grade compacta responsiva (2x3 no mobile, 3x2 no tablet, 6x1 no desktop)
    st.markdown(
        '<div class="kpi-grid">'
        f'<div class="kpi-card" title="Total de acertos / tudo. Dizer legítimo para tudo já dá ~85%!"><div class="kpi-lbl">Acurácia</div><div class="kpi-val accent">{m["accuracy"]:.1%}</div><div class="kpi-sub">Baseline preguiçoso: {base["accuracy"]:.1%}</div></div>'
        f'<div class="kpi-card" title="Dos ataques reais no teste, quantos % o modelo conseguiu pegar."><div class="kpi-lbl">Recall</div><div class="kpi-val good">{m["recall"]:.1%}</div><div class="kpi-sub">Ataques reais pegos</div></div>'
        f'<div class="kpi-card" title="Dos alertas disparados, quantos % eram ataque de verdade."><div class="kpi-lbl">Precision</div><div class="kpi-val">{m["precision"]:.1%}</div><div class="kpi-sub">Alertas que eram reais</div></div>'
        f'<div class="kpi-card" title="Média harmônica entre Precision e Recall — despenca se qualquer um dos dois for muito baixo."><div class="kpi-lbl">F1-Score</div><div class="kpi-val">{m["f1"]:.1%}</div><div class="kpi-sub">Equilíbrio Prec × Rec</div></div>'
        f'<div class="kpi-card" title="Ataques reais que o modelo liberou por engano (Falsos Negativos)."><div class="kpi-lbl">Passaram (FN)</div><div class="kpi-val bad">{m["fn"]:,}</div><div class="kpi-sub">Ataques não detectados</div></div>'
        f'<div class="kpi-card" title="Sites legítimos bloqueados por engano (Falsos Positivos)."><div class="kpi-lbl">Falsos (FP)</div><div class="kpi-val warn">{m["fp"]:,}</div><div class="kpi-sub">Alarmes falsos no SOC</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Leitura didática automática (contextual aos parâmetros ativos)
    notes = []
    warn = False
    if not dedup:
        notes.append("Você desligou a remoção de duplicatas — URLs repetidas podem cair no treino e no teste ('cola na prova').")
        warn = True
    if m["recall"] < 0.85:
        dicas = []
        if not balanced:
            dicas.append('ativar `class_weight="balanced"`')
        if analyzer == "word":
            dicas.append("mudar o analisador para `char (2–4)`")
        if threshold > 0.30:
            dicas.append("baixar o limiar")
        dica_txt = (" Tente " + ", ".join(dicas[:-1]) + (" ou " + dicas[-1] if len(dicas) > 1 else dicas[0]) + ".") if dicas else ""
        notes.append(
            f"Recall em **{m['recall']:.1%}**: **{m['fn']:,}** ataques passaram direto mesmo com acurácia de **{m['accuracy']:.1%}**.{dica_txt}"
        )
        warn = True
    elif m["precision"] < 0.70:
        notes.append(
            f"Recall alto (**{m['recall']:.1%}**), mas Precision baixa (**{m['precision']:.1%}**): **{m['fp']:,}** alarmes falsos para o SOC investigar. "
            "Subir o limiar reduz o ruído."
        )
        warn = True
    else:
        notes.append(
            f"Bom equilíbrio! O modelo pegou **{m['recall']:.1%}** dos ataques (**{m['tp']:,}** de **{m['total_attacks']:,}**) "
            f"com **{m['precision']:.1%}** de Precision. Mova o limiar acima para sentir o trade-off."
        )
    if warn:
        st.warning("**Leitura rápida:** " + " ".join(notes))
    else:
        st.success("**Leitura rápida:** " + " ".join(notes))

    # Spotlight do Passo 2 logo acima da Matriz de Confusão!
    if tour_step == 2:
        render_tour_spotlight(
            step=2,
            badge="👇 Olhe os 4 quadrados da Matriz à esquerda",
            title="Traduzindo a Matriz de Confusão: o que quem é de exatas lê em 3 segundos",
            body_html=(
                "Parece um nome assustador, mas a <strong>Matriz de Confusão</strong> é só uma tabelinha de 4 caixas separando acertos e erros. "
                "O segredo para ler sempre certo: a <strong>linha</strong> diz o que o link <strong>ERA na vida real</strong>; a <strong>coluna</strong> diz o que a <strong>IA previu</strong>:<br><br>"
                f"• <strong>Superior esquerdo ({m['tn']:,} OK):</strong> era site normal e a IA liberou — perfeito!<br>"
                f"• <strong>Superior direito ({m['fp']:,} Alarme falso — FP):</strong> era site normal, mas a IA bloqueou por engano (gera chamado e reclamação de usuário).<br>"
                f"• <strong>Inferior esquerdo em vermelho ({m['fn']:,} Passou! — FN):</strong> era ataque de verdade, mas a IA liberou — <strong>é aqui que mora o incidente de segurança!</strong><br>"
                f"• <strong>Inferior direito ({m['tp']:,} Ataque pego!):</strong> era ataque de verdade e a IA bloqueou!"
            ),
            concept_html=(
                f"<strong>💡 Olhe os dois quadrados de erro lado a lado:</strong> temos apenas <strong>{m['fp']:,} alarmes falsos</strong>, mas <strong>{m['fn']:,} ataques passando direto</strong>! "
                "O modelo está 'tímido' demais para disparar alertas. No Passo 3, vamos ver exatamente <em>por quê</em> ele ficou tímido assim — e como virar esse jogo!"
            ),
        )
        c2a, c2b = st.columns(2)
        c2a.button("⬅️ Voltar ao Passo 1", key="btn_s2_prev", use_container_width=True, on_click=tour_go, args=(1,))
        c2b.button("Próximo passo: Por que ele ficou tímido? (3/6) ➡️", key="btn_s2_next", type="primary", use_container_width=True, on_click=tour_go, args=(3,))

    # Matriz de Confusão + Curva de Trade-off
    col_cm, col_cv = st.columns(2)
    with col_cm:
        st.subheader("Matriz de Confusão (Teste)")
        st.pyplot(plot_confusion_matrix(m), use_container_width=True)
    with col_cv:
        st.subheader("Trade-off por Limiar (Recall × Precision)")
        st.pyplot(plot_tradeoff_curve(result["curve"], threshold), use_container_width=True)

    # Spotlight do Passo 6 logo acima de "Olhando por dentro" e "Testador Ao Vivo"!
    if tour_step == 6:
        render_tour_spotlight(
            step=6,
            badge="👇 Último passo — abra o capô do modelo abaixo",
            title="O que o modelo realmente aprendeu? (E por que você sempre deve auditar!)",
            body_html=(
                "Muita gente tem medo de IA achando que é uma 'caixa-preta mágica'. Aqui usamos <strong>Regressão Logística</strong> de propósito porque ela é <strong>100% transparente</strong>: "
                "funciona como uma <strong>balança de pontos</strong>.<br><br>"
                "• Na tabela da esquerda (<strong>pesos positivos</strong>), veja os pedaços que mais gritam <em>'isso parece golpe!'</em> (como <code>.exe</code>, <code>/wp-</code>, <code>ogin</code>).<br>"
                "• Na tabela da direita (<strong>pesos negativos</strong>), veja os pedaços que acalmam o modelo (como <code>.edu</code>, <code>.gov</code>, <code>wiki</code>).<br><br>"
                "<strong>Olha que interessante no Testador Ao Vivo logo abaixo:</strong> o simulador mostra a URL <code>paypa1-secure-login.com/verify/account</code> fatiada nos pedaços dela "
                "(<em>Primeiros tokens</em>) e separa em duas tabelas <strong>exatamente quais pedaços empurraram para bloquear</strong> e <strong>quais empurraram para liberar</strong>!"
            ),
            concept_html=(
                "<strong>💡 Um segredo importante de auditoria em Cyber Security:</strong><br>"
                "Se depois você abrir <strong>⚙️ Personalizar Parâmetros</strong> e aumentar a amostra para <strong>150k URLs</strong>, vai ver aparecerem termos como <code>'2015'</code> como malicioso e "
                "<code>'mysp'</code> (MySpace!) como legítimo. Agora você consegue perceber por que não dá para confiar cegamente na nota do laboratório? "
                "O modelo também aprende o 'sotaque' da época em que a base foi coletada — e é isso que testamos na <strong>Demo 2</strong>!"
            ),
            mission_html=(
                "🎯 <strong>Missão final:</strong> digite um link seu (real ou um phishing inventado de banco) no <strong>Testador Ao Vivo</strong> abaixo para ver a balança reagir ao vivo. "
                "Quando se sentir pronto, clique em <strong>🧠 Abrir Quiz</strong> abaixo para testar o que aprendeu!"
            ),
        )
        c6a, c6b, c6c = st.columns([1.0, 1.3, 1.1])
        c6a.button("⬅️ Voltar ao Passo 5", key="btn_s6_prev", use_container_width=True, on_click=tour_go, args=(5,))
        with c6b:
            if st.button("🧠 Abrir Quiz no Guia de Estudo", key="btn_s6_quiz", type="primary", use_container_width=True):
                show_study_guide()
        c6c.button("✅ Concluir Tour", key="btn_s6_done", use_container_width=True, on_click=end_tour)

    # Raio-X do modelo
    st.subheader("Olhando por dentro: o que o modelo aprendeu?")
    w1, w2 = st.columns(2)
    with w1:
        st.markdown("**Top sinais que puxam para MALICIOSO** *(pesos positivos)*")
        st.dataframe(result["top_mal"], hide_index=True, use_container_width=True)
    with w2:
        st.markdown("**Top sinais que puxam para LEGÍTIMO** *(pesos negativos)*")
        st.dataframe(result["top_leg"], hide_index=True, use_container_width=True)

    # Testador Ao Vivo com Explicabilidade
    st.subheader("Testador Ao Vivo + Por que o modelo decidiu assim?")
    user_url = st.text_input(
        "Digite qualquer URL (real ou inventada) para testar:",
        value="paypa1-secure-login.com/verify/account",
        help="Compare o risco e os tokens gerados alternando entre Preset 1 (palavras) e Preset 3 (pedaços de letras)!",
    )
    if user_url.strip():
        exp = explain_url(result["modelo"], result["vec"], bool(clean_url), user_url.strip(), threshold)
        if exp["verdict"] == "BLOQUEAR":
            st.error(f"**Risco estimado: {exp['prob']:.1%} — Decisão: BLOQUEAR** (limiar {threshold:.2f}) · URL limpa: `{exp['cleaned']}`")
        else:
            st.success(f"**Risco estimado: {exp['prob']:.1%} — Decisão: LIBERAR** (limiar {threshold:.2f}) · URL limpa: `{exp['cleaned']}`")
        preview_toks = ", ".join(repr(t) for t in exp["tokens"][:20])
        if len(exp["tokens"]) > 20:
            preview_toks += ", ..."
        st.caption(
            f"A URL gerou **{len(exp['tokens'])}** pedaços/palavras (**{exp['unique_tokens']}** únicos; **{exp['matched']}** reconhecidos no vocabulário; "
            f"intercepto base = `{exp['intercept']}`). A coluna `contrib` mede o empurrão na escala *log-odds* (não é % direta). "
            f"Primeiros tokens (`{analyzer}`): `{preview_toks}`"
        )
        e1, e2 = st.columns(2)
        with e1:
            st.markdown("**Pedaços que EMPURRARAM para MALICIOSO**")
            if exp["push_mal"]:
                st.dataframe(pd.DataFrame(exp["push_mal"]), hide_index=True, use_container_width=True)
            else:
                st.caption("Nenhum sinal malicioso reconhecido.")
        with e2:
            st.markdown("**Pedaços que EMPURRARAM para LEGÍTIMO**")
            if exp["push_leg"]:
                st.dataframe(pd.DataFrame(exp["push_leg"]), hide_index=True, use_container_width=True)
            else:
                st.caption("Nenhum sinal legítimo reconhecido.")

    # Amostra rápida + Histórico
    with st.expander("Amostra rápida de URLs (atualiza com o limiar)", expanded=True):
        rows = []
        for url, real in PRESET_URLS:
            c = limpar_url(url) if clean_url else url
            p = float(result["modelo"].predict_proba(result["vec"].transform([c]))[0, 1])
            ver = "🚫 Bloquear" if p >= threshold else "✅ Liberar"
            ok = (p >= threshold) == (real == "maliciosa")
            rows.append({
                "URL": url,
                "Real": "Maliciosa" if real == "maliciosa" else "Legítima",
                "Risco": f"{p:.0%}",
                "Decisão": ver,
                "OK": "✅" if ok else "❌",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    st.subheader("Histórico de Experimentos (sua sessão)")
    st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True, use_container_width=True)

    st.divider()
    st.caption(
        "**Créditos:** adaptado do material aberto do **Prof. Dr. Ahirton Lopes** — "
        "[ahirtonlopes/AI-and-Robotics-Trends](https://github.com/ahirtonlopes/AI-and-Robotics-Trends) "
        "(MBA em Cyber Security — FIAP, turma 11SEGR). "
        "Base de dados: Kaggle URL Dataset (`antonyj453/urldataset`). "
        "Código desta adaptação interativa em [ztgustavo/demo1-phishing-lab](https://github.com/ztgustavo/demo1-phishing-lab) sob licença MIT."
    )


if __name__ == "__main__":
    render_app()
