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
    1: "A armadilha da Acurácia (Preset 1 — palavras inteiras)",
    2: "Traduzindo a Matriz de Confusão (os 4 quadrados)",
    3: "Deixando o alarme mais sensível (Preset 2 — balanceamento)",
    4: "Fatiando a URL em pedaços de letras (Preset 3 — char 2–4)",
    5: "Sua vez: controle o Limiar (Threshold) e leia o gráfico!",
    6: "Abrindo o capô: o que o modelo aprendeu + teste sua URL!",
}


def render_kpi_grid(m: dict[str, Any], base: dict[str, Any], focus_keys: set[str] | None = None) -> None:
    cards = [
        ("acc", "Acurácia", f"{m['accuracy']:.1%}", "accent", f"Baseline preguiçoso: {base['accuracy']:.1%}", "Total de acertos / tudo. Dizer legítimo para tudo já dá ~85%!"),
        ("rec", "Recall", f"{m['recall']:.1%}", "good", f"{m['tp']:,} de {m['total_attacks']:,} ataques pegos", "Dos ataques reais no teste, quantos % o modelo conseguiu pegar."),
        ("prec", "Precision", f"{m['precision']:.1%}", "", "Alertas que eram reais", "Dos alertas disparados, quantos % eram ataque de verdade."),
        ("f1", "F1-Score", f"{m['f1']:.1%}", "", "Equilíbrio Prec × Rec", "Média harmônica entre Precision e Recall — despenca se qualquer um dos dois for muito baixo."),
        ("fn", "Passaram (FN)", f"{m['fn']:,}", "bad", "Ataques não detectados", "Ataques reais que o modelo liberou por engano (Falsos Negativos)."),
        ("fp", "Falsos (FP)", f"{m['fp']:,}", "warn", "Alarmes falsos no SOC", "Sites legítimos bloqueados por engano (Falsos Positivos)."),
    ]
    parts = ['<div class="kpi-grid">']
    for k, lbl, val, vcls, sub, tip in cards:
        if focus_keys is None:
            cls = "kpi-card"
            tag = ""
        elif k in focus_keys:
            cls = "kpi-card kpi-focus"
            tag = '<span class="kpi-tag">FOCO DO TOUR</span>'
        else:
            cls = "kpi-card kpi-dim"
            tag = ""
        val_cls = f"kpi-val {vcls}".strip()
        parts.append(
            f'<div class="{cls}" title="{tip}">'
            f'<div class="kpi-top"><span class="kpi-lbl">{lbl}</span>{tag}</div>'
            f'<div class="{val_cls}">{val}</div>'
            f'<div class="kpi-sub">{sub}</div></div>'
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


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
        f'<div class="tour-head"><span class="tour-badge">🧭 TOUR GUIADO · {badge}</span>'
        f'<span class="tour-step-pill">Passo {step} de {TOUR_TOTAL_STEPS}</span></div>'
        f'<div class="tour-title">{title}</div>'
        f'<div class="tour-body">{body_html}</div>'
        f'<div class="tour-concept">{concept_html}</div>'
        + mission_block
        + '</div>',
        unsafe_allow_html=True,
    )


def render_sim_label(text: str) -> None:
    st.markdown(
        f'<div class="sim-stage-lbl">🖥️ SIMULADOR · {text}</div>',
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
        "📖 Conceitos e Fundamentos",
        "🎛️ Como usar o Simulador",
        "🧠 Teste seu entendimento",
    ])

    with tab_flow:
        st.markdown(
            """
            ### 1. O problema que estamos resolvendo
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

            ### 3. Glossário de conceitos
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
            > 💡 Para acompanhar um roteiro interativo passo a passo diretamente na tela, feche esta janela e clique no botão âmbar **`🧭 Tour Guiado (Passo a passo)`** no topo da página.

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
                    st.success(f"**Correto.** {q['explicacao']}")
                else:
                    st.error(f"**Incorreto.** Resposta certa: **{q['correta']}**. {q['explicacao']}")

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
            min-width: 0;
            transition: opacity 0.2s ease, border-color 0.2s ease;
        }
        .kpi-card.kpi-focus {
            background: #1b1d26;
            border: 2px solid #f59e0b;
            box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.22);
        }
        .kpi-card.kpi-dim {
            opacity: 0.42;
        }
        .kpi-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 4px;
        }
        .kpi-tag {
            background: #3b2806;
            border: 1px solid #f59e0b;
            color: #fde68a;
            font-size: 0.58rem;
            font-weight: 700;
            padding: 1px 5px;
            border-radius: 999px;
            white-space: nowrap;
        }
        .sim-stage-lbl {
            display: inline-block;
            background: #161b26;
            border: 1px solid #334155;
            color: #94a3b8;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            padding: 3px 10px;
            border-radius: 6px;
            margin: 8px 0 4px;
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
            background: #362506 !important;
            border-color: #f59e0b !important;
            color: #fef3c7 !important;
            font-weight: 600 !important;
        }
        [class*="st-key-btn_tour"] button:hover {
            background: #4b3308 !important;
            border-color: #fbbf24 !important;
        }
        .tour-bar {
            background: #231a08;
            border: 1.5px solid #f59e0b;
            border-left: 5px solid #f59e0b;
            border-radius: 10px;
            padding: 10px 14px;
            margin: 8px 0 10px;
        }
        .tour-bar-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
            margin-bottom: 4px;
        }
        .tour-bar-title {
            font-size: 0.94rem;
            font-weight: 700;
            color: #fef3c7;
        }
        .tour-progress-bg {
            height: 6px;
            background: #3b2d13;
            border-radius: 999px;
            overflow: hidden;
            margin-top: 6px;
        }
        .tour-progress-fg {
            height: 100%;
            background: linear-gradient(90deg, #f59e0b, #fbbf24);
            border-radius: 999px;
        }
        .tour-spot {
            background: #211808;
            border: 1.5px dashed #f59e0b;
            border-left: 5px solid #f59e0b;
            border-radius: 10px;
            padding: 13px 16px;
            margin: 10px 0 12px;
        }
        .tour-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
            margin-bottom: 7px;
        }
        .tour-badge {
            background: #3b2806;
            border: 1px solid #f59e0b;
            color: #fde68a;
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            padding: 3px 9px;
            border-radius: 999px;
        }
        .tour-step-pill {
            font-size: 0.76rem;
            color: #fcd34d;
            font-weight: 600;
        }
        .tour-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #fffbeb;
            margin-bottom: 6px;
        }
        .tour-body {
            font-size: 0.89rem;
            line-height: 1.52;
            color: #f1f5f9;
            margin-bottom: 9px;
        }
        .tour-concept {
            background: rgba(245, 158, 11, 0.10);
            border-left: 3px solid #fbbf24;
            border-radius: 6px;
            padding: 8px 11px;
            font-size: 0.85rem;
            line-height: 1.5;
            color: #fef3c7;
        }
        .tour-mission {
            background: rgba(251, 191, 36, 0.14);
            border: 1px solid rgba(245, 158, 11, 0.45);
            border-radius: 6px;
            padding: 8px 11px;
            margin-top: 9px;
            font-size: 0.86rem;
            line-height: 1.48;
            color: #fffbeb;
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
        "Use o **🧭 Tour Guiado** para um roteiro passo a passo ou explore os cenários livremente."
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
                "🧭 Tour Guiado (Passo a passo)",
                key="btn_tour_start",
                use_container_width=True,
                on_click=start_tour,
                help="Modo guiado em 6 passos: destaca exatamente onde olhar na tela e explica os conceitos sem pressupor conhecimento prévio.",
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

    # Barra compacta de controle no topo quando o Tour Guiado está ativo
    if tour_step > 0:
        t_title = TOUR_META[tour_step]
        pct = int(round((tour_step / TOUR_TOTAL_STEPS) * 100))
        st.markdown(
            '<div class="tour-bar">'
            f'<div class="tour-bar-top"><span class="tour-bar-title">🧭 Tour Guiado — Passo {tour_step} de {TOUR_TOTAL_STEPS}: {t_title}</span>'
            f'<span class="tour-step-pill">{pct}% concluído</span></div>'
            f'<div class="tour-progress-bg"><div class="tour-progress-fg" style="width:{pct}%;"></div></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        tn1, tn2, tn3 = st.columns([1.0, 1.4, 0.9])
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
                if st.button("🧠 Fazer o Quiz (Guia de Estudo)", key="btn_top_quiz", type="primary", use_container_width=True):
                    show_study_guide()
        with tn3:
            st.button("✖️ Sair do tour", key="btn_top_exit", use_container_width=True, on_click=end_tour)

    glossary_slot = st.empty()
    if show_glossary:
        glossary_slot.markdown(
            '<div class="gloss-grid">'
            '<div class="gloss-card"><strong>Acurácia</strong>% de acertos totais. Engana em base desbalanceada (dizer "legítimo" para tudo já dá ~85%).</div>'
            '<div class="gloss-card"><strong>Recall</strong>Dos ataques reais, quantos o alarme pegou. Métrica mais crítica em segurança.</div>'
            '<div class="gloss-card"><strong>Precision</strong>Dos alertas emitidos, quantos eram ataque real. Mede o ruído (falsos positivos) no SOC.</div>'
            '<div class="gloss-card"><strong>Limiar (Threshold)</strong>Nota de corte (0 a 1). Acima bloqueia; abaixo libera. Controla o trade-off Recall × FP.</div>'
            '<div class="gloss-card"><strong>Falso Negativo (FN)</strong>Ataque real liberado como legítimo (o alarme não tocou com o ladrão dentro).</div>'
            '<div class="gloss-card"><strong>Falso Positivo (FP)</strong>Site legítimo bloqueado por engano (alarme tocou à toa).</div>'
            '<div class="gloss-card"><strong>TF-IDF</strong>Converte texto da URL em números, dando peso maior a pedaços raros e distintivos.</div>'
            '<div class="gloss-card"><strong>Regressão Logística</strong>Modelo transparente que soma pesos de cada pedaço para calcular o risco (0–100%).</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    # Usa sempre os parâmetros aplicados (do último Preset, do Tour ou do botão "Treinar")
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

    y_test = result["y_test"]
    probs_test = result["probs_test"]
    base = result["baseline"]
    ds = result["data_stats"]

    # =========================================================================
    # MODO PALCO FOCADO (quando Tour Guiado está ativo: zero rolagem cega!)
    # =========================================================================
    if tour_step > 0:
        threshold = float(st.session_state.threshold)
        m = compute_metrics(y_test, (probs_test >= threshold).astype(int))

        if tour_step == 1:
            render_sim_label("Painel de Resultados — Preset 1: Base (palavras inteiras)")
            render_kpi_grid(m, base, focus_keys={"acc", "rec", "fn"})
            render_tour_spotlight(
                step=1,
                badge="👆 Olhe os 3 blocos destacados em âmbar acima",
                title="Por que 94% de Acurácia aqui esconde um problema sério?",
                body_html=(
                    f"O simulador está rodando o <strong>Preset 1</strong> (o modelo mais simples, que lê apenas palavras inteiras da URL). "
                    f"Olhe para o bloco <strong>Acurácia ({m['accuracy']:.1%})</strong> acima: isoladamente, o número parece alto.<br><br>"
                    f"<strong>O que precisa ser observado junto:</strong> na prova final temos <strong>{m['total_legit']:,} links normais (~85%)</strong> e "
                    f"<strong>{m['total_attacks']:,} ataques (~15%)</strong>. Um sistema preguiçoso que <em>nunca</em> bloqueasse nada "
                    f"(respondesse 'legítimo' para 100% dos links) já acertaria <strong>{base['accuracy']:.1%}</strong>. "
                    f"Olhando o bloco vermelho destacado <strong>Passaram (FN): {m['fn']:,} ataques reais passaram sem bloqueio</strong> — "
                    f"deixando o <strong>Recall</strong> em apenas <strong>{m['recall']:.1%}</strong> (mais de 1 em cada 3 ataques escapou)."
                ),
                concept_html=(
                    f"<strong>Conceitos em jogo nos 3 blocos destacados acima:</strong><br>"
                    f"• <strong>Acurácia ({m['accuracy']:.1%}):</strong> percentual de acertos totais. Em bases desbalanceadas, a classe majoritária (85% normais) mascara os erros nos ataques. "
                    f"(<em>Baseline preguiçoso = {base['accuracy']:.1%}</em> é a referência mínima de um chute constante.)<br>"
                    f"• <strong>Recall ({m['recall']:.1%}):</strong> dos {m['total_attacks']:,} ataques reais do teste, quantos % o modelo detectou ({m['tp']:,} ÷ {m['total_attacks']:,}).<br>"
                    f"• <strong>Passaram — FN ({m['fn']:,}):</strong> Falso Negativo = ataque real liberado por engano."
                ),
                mission_html=(
                    "<strong>Pergunta de verificação:</strong> olhando os 3 blocos destacados acima, faz sentido aprovar este modelo para produção com base nos 94% de Acurácia?"
                ),
            )
            q1_ans = st.radio(
                "Resposta (Passo 1):",
                options=[
                    "Sim — 94% de acurácia já indica desempenho adequado",
                    "Não — o Recall está baixo e centenas de ataques reais estão passando direto (FN)",
                ],
                index=None,
                key="tour_q1",
            )
            if q1_ans is not None:
                if q1_ans.startswith("Não"):
                    st.success(f"**Correto.** Com **{m['fn']:,} ataques passando direto** (Recall de {m['recall']:.1%}), a acurácia de {m['accuracy']:.1%} não justifica colocar o modelo em produção. Avance para o **Passo 2** para ver esses mesmos erros separados na Matriz de Confusão.")
                else:
                    st.error(f"**Incorreto.** Apesar da acurácia de {m['accuracy']:.1%}, **{m['fn']:,} ataques reais passaram sem bloqueio** (Recall de apenas {m['recall']:.1%}). Em segurança, acurácia isolada mascara falhas na classe minoritária. Avance para o **Passo 2** para ver isso na Matriz de Confusão.")

        elif tour_step == 2:
            c_left, c_right = st.columns([1.05, 1.25])
            with c_left:
                render_sim_label("Matriz de Confusão — Preset 1 (mesmos dados do Passo 1)")
                st.pyplot(plot_confusion_matrix(m), use_container_width=True)
            with c_right:
                render_tour_spotlight(
                    step=2,
                    badge="👈 Olhe os 4 quadrados do simulador ao lado",
                    title="Como ler a Matriz de Confusão",
                    body_html=(
                        "A <strong>Matriz de Confusão</strong> abre os resultados em 4 caixas separando acertos e erros por tipo. "
                        "A regra de leitura é fixa: a <strong>linha</strong> mostra o que o link <strong>ERA na realidade</strong>; a <strong>coluna</strong> mostra o que o <strong>modelo previu</strong>:<br><br>"
                        f"• <strong>Superior esquerdo ({m['tn']:,} OK):</strong> era legítimo e o modelo liberou.<br>"
                        f"• <strong>Superior direito ({m['fp']:,} Alarme falso — FP):</strong> era legítimo, mas o modelo bloqueou por engano (gera ruído no SOC e impacto ao usuário).<br>"
                        f"• <strong>Inferior esquerdo em vermelho ({m['fn']:,} Passou! — FN):</strong> era ataque real, mas o modelo liberou — onde ocorre o incidente.<br>"
                        f"• <strong>Inferior direito ({m['tp']:,} Ataque pego!):</strong> era ataque real e o modelo bloqueou."
                    ),
                    concept_html=(
                        f"<strong>Leitura analítica dos erros:</strong> há apenas <strong>{m['fp']:,} alarmes falsos</strong>, contra <strong>{m['fn']:,} ataques liberados</strong>. "
                        "O modelo está excessivamente conservador para emitir alertas. No <strong>Passo 3</strong>, veremos o motivo estatístico disso e como ajustar."
                    ),
                )

        elif tour_step == 3:
            render_sim_label("Painel de Resultados — Preset 2: + Balanceado (ativo)")
            render_kpi_grid(m, base, focus_keys={"rec", "prec", "fn", "fp"})
            render_tour_spotlight(
                step=3,
                badge="👆 Compare os 4 blocos destacados acima",
                title="Por que o modelo ignorou tantos ataques — e o efeito do Balanceamento",
                body_html=(
                    "<strong>Causa no Passo 1:</strong> na base de treino há quase <strong>6 links normais para cada 1 ataque</strong> (85% vs 15%). "
                    "Na função de erro padrão, errar um link legítimo e errar um ataque têm o <strong>mesmo peso (1)</strong> — então, na dúvida, o algoritmo favorece a classe majoritária ('legítimo').<br><br>"
                    f"<strong>O que mudou no Preset 2 (+ Balanceado):</strong> ativamos <code>class_weight='balanced'</code>, instruindo o treino a punir erros em ataques com peso ~5,5× maior.<br><br>"
                    f"<strong>Resultado nos 4 blocos destacados acima:</strong> o <strong>Recall subiu para {m['recall']:.1%}</strong> e <strong>Passaram (FN)</strong> caiu para <strong>{m['fn']:,}</strong>. "
                    f"<strong>Efeito colateral:</strong> <strong>Falsos (FP)</strong> subiu para <strong>{m['fp']:,}</strong> sites legítimos bloqueados por engano, "
                    f"reduzindo a <strong>Precision</strong> para <strong>{m['precision']:.1%}</strong>."
                ),
                concept_html=(
                    "<strong>Conceitos em jogo:</strong><br>"
                    "• <strong>Precision:</strong> de todos os alertas emitidos pelo sistema, quantos % eram ataques reais (mede o volume de trabalho desperdiçado no SOC).<br>"
                    "• <strong>Trade-off:</strong> aumentar a sensibilidade eleva o Recall, mas quase sempre eleva também os falsos positivos (FP). "
                    "No <strong>Passo 4</strong>, vamos alterar a forma como o texto da URL é representado para melhorar o detector sem depender só de sensibilidade."
                ),
            )

        elif tour_step == 4:
            render_sim_label("Painel de Resultados — Preset 3: + N-gramas 2–4 chars (ativo)")
            render_kpi_grid(m, base, focus_keys={"rec", "f1", "fn"})
            render_tour_spotlight(
                step=4,
                badge="👆 Veja a mudança nos 3 blocos destacados acima",
                title="Por que fatiar a URL em pedaços de letras supera ler palavras inteiras",
                body_html=(
                    "Nos passos anteriores, o modelo lia apenas <strong>palavras inteiras</strong> (<code>word</code>). "
                    "Quando um atacante registra <code>paypa1-secure-login.com</code> (trocando <code>l</code> por <code>1</code>), o token <code>'paypa1'</code> "
                    "não existe no vocabulário de palavras conhecidas — o sinal se perde.<br><br>"
                    f"<strong>O que mudou no Preset 3 (+ N-gramas 2–4 chars):</strong> o texto da URL foi fatiado em <strong>sequências de 2, 3 e 4 caracteres</strong> "
                    f"(<code>'pa'</code>, <code>'ay'</code>, <code>'pa1'</code>, <code>'ypa1'</code>, <code>'ogin'</code>, <code>'/wp-'</code>). "
                    f"Mesmo em palavras inventadas ou ofuscadas, esses subpedaços preservam o padrão suspeito.<br><br>"
                    f"<strong>Resultado nos blocos destacados acima:</strong> o <strong>Recall subiu para {m['recall']:.1%}</strong> ({m['tp']:,} de {m['total_attacks']:,} ataques pegos), "
                    f"<strong>Passaram (FN)</strong> caiu para <strong>{m['fn']:,}</strong> e o <strong>F1-Score</strong> chegou a <strong>{m['f1']:.1%}</strong>."
                ),
                concept_html=(
                    "<strong>Conceitos em jogo (TF-IDF, N-gramas e F1-Score):</strong><br>"
                    "• <strong>TF-IDF:</strong> converte os pedaços de texto em números, dando peso maior a padrões raros e discriminativos (<code>.exe</code>, <code>/wp-</code>) e peso menor a termos genéricos (<code>.com</code>).<br>"
                    "• <strong>N-gramas de caracteres (2–4):</strong> fatiamento deslizante do texto em blocos de 2 a 4 letras.<br>"
                    "• <strong>F1-Score:</strong> média harmônica entre Precision e Recall — só fica alta quando ambas as métricas têm bom desempenho."
                ),
            )

        elif tour_step == 5:
            render_sim_label("Controle de Limiar + Painel de Resultados — Preset 3")
            threshold = st.slider(
                "Limiar de Decisão (Threshold) em Tempo Real — arraste para testar (ex.: 0.20 vs 0.85):",
                min_value=0.05, max_value=0.99, step=0.01, key="threshold",
                help="Nota de corte de 0 a 1: acima dela o sistema bloqueia a URL. Menor = pega mais ataques (+Recall) e gera mais alarmes falsos (+FP).",
            )
            m = compute_metrics(y_test, (probs_test >= threshold).astype(int))
            render_kpi_grid(m, base, focus_keys={"rec", "prec", "fn", "fp"})

            moved = abs(float(threshold) - 0.50) >= 0.05
            if moved:
                mission_txt = (
                    f"<strong>Efeito observado no limiar {threshold:.2f} (sem retreinar o modelo):</strong> "
                    f"Recall = <strong>{m['recall']:.1%}</strong> (<strong>{m['fn']:,} FN</strong>) · "
                    f"Precision = <strong>{m['precision']:.1%}</strong> (<strong>{m['fp']:,} FP</strong>). "
                    "Teste também o extremo oposto (ex.: 0.20 vs 0.85) para comparar o custo operacional de cada escolha."
                )
            else:
                mission_txt = (
                    "<strong>Experimento prático:</strong> arraste o controle <strong>Limiar de Decisão</strong> acima para "
                    "<strong>0.20</strong> e depois para <strong>0.85</strong>. Observe a <strong>linha tracejada amarela</strong> se deslocar no gráfico à esquerda e o impacto imediato em FN e FP."
                )
            c5_l, c5_r = st.columns([1.05, 1.25])
            with c5_l:
                render_sim_label("Gráfico Trade-off por Limiar (Recall × Precision)")
                st.pyplot(plot_tradeoff_curve(result["curve"], threshold), use_container_width=True)
            with c5_r:
                render_tour_spotlight(
                    step=5,
                    badge="👈 Olhe o gráfico ao lado e ajuste o controle acima",
                    title="Como o Limiar (Threshold) aparece no gráfico",
                    body_html=(
                        "Para cada link, o modelo calcula uma <strong>probabilidade de 0% a 100%</strong>. "
                        "O <strong>Limiar</strong> é a nota de corte escolhida pela operação (padrão <code>0.50</code>): acima bloqueia; abaixo libera.<br><br>"
                        "<strong>Leitura das duas curvas no gráfico à esquerda:</strong><br>"
                        "• <strong>Linha verde (Recall):</strong> deslocando o limiar para a <strong>esquerda</strong> (valores baixos), o Recall sobe — mais ataques bloqueados.<br>"
                        "• <strong>Linha azul (Precision):</strong> deslocando para a esquerda, a Precision <strong>cai</strong> (mais alarmes falsos); deslocando para a <strong>direita</strong>, a Precision se aproxima de 100%, mas o Recall despenca."
                    ),
                    concept_html=(
                        "<strong>Decisão de negócio:</strong> não existe um limiar único ótimo para todas as empresas. "
                        "Transações financeiras críticas tendem a operar com limiar mais baixo; filtros de e-mail corporativo de alto volume tendem a exigir limiar mais alto."
                    ),
                    mission_html=mission_txt,
                )

        elif tour_step == 6:
            render_tour_spotlight(
                step=6,
                badge="👇 Inspecione o Testador Ao Vivo e os Pesos abaixo",
                title="Auditando o modelo: o que ele aprendeu e como decide em uma URL",
                body_html=(
                    "A <strong>Regressão Logística</strong> é um modelo linear transparente: funciona como uma soma ponderada. "
                    "Cada pedaço da URL recebe um peso — positivo empurra para <strong>MALICIOSO</strong>, negativo empurra para <strong>LEGÍTIMO</strong>. "
                    "No <strong>Testador Ao Vivo</strong> abaixo, você vê os pedaços extraídos da URL e exatamente quais empurraram a decisão para cada lado."
                ),
                concept_html=(
                    "<strong>Ponto de auditoria em Cyber Security:</strong> se após sair do tour você aumentar a amostra para <strong>150k</strong> em <em>Personalizar Parâmetros</em>, "
                    "verá termos como <code>'2015'</code> (malicioso) e <code>'mysp'</code> (MySpace, legítimo) entre os maiores pesos — evidência de que o modelo também memoriza artefatos temporais da coleta (tema da <strong>Demo 2</strong>)."
                ),
                mission_html=(
                    "<strong>Teste prático:</strong> substitua a URL abaixo por um domínio real ou por um link de phishing fictício para observar a mudança de risco e dos pesos. "
                    "Ao finalizar, abra o <strong>Quiz</strong> no botão do topo ou clique em <strong>Sair do tour</strong> para usar o simulador completo."
                ),
            )
            render_sim_label("Testador Ao Vivo — Explicabilidade por URL")
            user_url = st.text_input(
                "Digite qualquer URL (real ou inventada) para testar:",
                value="paypa1-secure-login.com/verify/account",
                key="tour_live_url",
            )
            if user_url.strip():
                exp = explain_url(result["modelo"], result["vec"], bool(clean_url), user_url.strip(), threshold)
                if exp["verdict"] == "BLOQUEAR":
                    st.error(f"**Risco estimado: {exp['prob']:.1%} — Decisão: BLOQUEAR** (limiar {threshold:.2f}) · URL limpa: `{exp['cleaned']}`")
                else:
                    st.success(f"**Risco estimado: {exp['prob']:.1%} — Decisão: LIBERAR** (limiar {threshold:.2f}) · URL limpa: `{exp['cleaned']}`")
                preview_toks = ", ".join(repr(t) for t in exp["tokens"][:18]) + (", ..." if len(exp["tokens"]) > 18 else "")
                st.caption(
                    f"Pedaços extraídos (`{analyzer}`): `{preview_toks}` · **{exp['unique_tokens']}** únicos (**{exp['matched']}** no vocabulário; intercepto = `{exp['intercept']}`)."
                )
                e1, e2 = st.columns(2)
                with e1:
                    st.markdown("**Pedaços que EMPURRARAM para MALICIOSO**")
                    st.dataframe(pd.DataFrame(exp["push_mal"]), hide_index=True, use_container_width=True) if exp["push_mal"] else st.caption("Nenhum sinal malicioso.")
                with e2:
                    st.markdown("**Pedaços que EMPURRARAM para LEGÍTIMO**")
                    st.dataframe(pd.DataFrame(exp["push_leg"]), hide_index=True, use_container_width=True) if exp["push_leg"] else st.caption("Nenhum sinal legítimo.")
            with st.expander("🔍 Ver Top 12 sinais gerais que o modelo aprendeu na base inteira", expanded=False):
                w1, w2 = st.columns(2)
                with w1:
                    st.markdown("**Top MALICIOSO** *(pesos positivos)*")
                    st.dataframe(result["top_mal"], hide_index=True, use_container_width=True)
                with w2:
                    st.markdown("**Top LEGÍTIMO** *(pesos negativos)*")
                    st.dataframe(result["top_leg"], hide_index=True, use_container_width=True)

        st.divider()
        st.caption(
            "**Créditos:** adaptado do material aberto do **Prof. Dr. Ahirton Lopes** — "
            "[ahirtonlopes/AI-and-Robotics-Trends](https://github.com/ahirtonlopes/AI-and-Robotics-Trends) "
            "(MBA em Cyber Security — FIAP, turma 11SEGR). "
            "Base de dados: Kaggle URL Dataset (`antonyj453/urldataset`). "
            "Código desta adaptação interativa em [ztgustavo/demo1-phishing-lab](https://github.com/ztgustavo/demo1-phishing-lab) sob licença MIT."
        )
        return

    # =========================================================================
    # MODO EXPLORAÇÃO LIVRE (tour_step == 0: simulador completo!)
    # =========================================================================
    with st.expander("⚙️ Personalizar Parâmetros (Dados, TF-IDF e Regressão Logística)", expanded=False):
        with st.form("params_form", border=False):
            col_d, col_v, col_m = st.columns(3)

            with col_d:
                st.markdown("**1. Dados & Pré-processamento**")
                st.select_slider(
                    "Tamanho da amostra",
                    options=[20000, 50000, 100000, 150000],
                    key="f_sample_size",
                    format_func=lambda x: f"{x // 1000}k URLs",
                    help="Quantas URLs da base usar no treino+teste. 50k é rápido (~2s) e excelente para experimentar.",
                )
                st.checkbox(
                    "Padronizar URL (http/https/www)",
                    key="f_clean_url",
                    help="Deixa tudo minúsculo e remove http://, https://, www. e barra final para evitar atalhos artificiais.",
                )
                st.checkbox(
                    "Remover URLs duplicadas",
                    key="f_dedup",
                    help="Evita que a mesma URL caia no treino e no teste ('colar na prova') inflando a nota.",
                )
                st.checkbox(
                    "Divisão estratificada",
                    key="f_stratify",
                    help="Mantém a mesma proporção (~15%) de URLs maliciosas no treino e no teste.",
                )
                st.slider(
                    "Proporção de teste",
                    0.10, 0.40, step=0.05, key="f_test_size",
                    help="Fatia escondida do modelo para a 'prova final' (padrão: 20%, regra 80/20).",
                )
                st.number_input(
                    "Seed (semente aleatória)",
                    min_value=0, max_value=9999, step=1, key="f_seed",
                    help="Fixa o sorteio para que repetir o experimento dê sempre o mesmo resultado.",
                )

            with col_v:
                st.markdown("**2. Vetorização (TF-IDF)**")
                st.selectbox(
                    "Analisador (como quebra a URL)",
                    options=["word", "char", "char_wb"],
                    key="f_analyzer",
                    help="'word' olha palavras inteiras; 'char' olha pedaços de letras pela URL toda (captura paypa1, amaz0n); 'char_wb' gera pedaços apenas dentro dos limites de cada palavra.",
                )
                c1, c2 = st.columns(2)
                c1.number_input(
                    "N-gram mín", min_value=1, max_value=5, key="f_ngram_min",
                    help="Menor tamanho de pedaço extraído (ex.: 2 em char gera pares de letras).",
                )
                c2.number_input(
                    "N-gram máx", min_value=1, max_value=5, key="f_ngram_max",
                    help="Maior tamanho de pedaço extraído (ex.: 2 a 4 cria blocos de 2, 3 e 4 letras).",
                )
                st.slider(
                    "Vocabulário máximo",
                    10000, 150000, step=10000, key="f_max_features",
                    help="Limite de pedaços/palavras diferentes memorizados pelo TF-IDF.",
                )
                st.checkbox(
                    "sublinear_tf (escala log)",
                    key="f_sublinear_tf",
                    help="Usa escala logarítmica na repetição de um mesmo pedaço dentro da URL.",
                )

            with col_m:
                st.markdown("**3. Regressão Logística**")
                st.checkbox(
                    'class_weight="balanced"',
                    key="f_balanced",
                    help="Faz errar um ataque (classe rara, ~15%) pesar ~5,5x mais no treino. Sobe o Recall, mas aumenta FP.",
                )
                st.slider(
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

    unique_after_dedup = ds["total_raw"] - ds["dups_removed"]
    st.info(
        f"**Pipeline:** {ds['total_raw']:,} URLs brutas → **{ds['dups_removed']:,}** duplicatas removidas "
        f"({unique_after_dedup:,} únicas) → amostra aleatória de **{ds['used_rows']:,}** URLs (**{ds['pct_malicious']:.1%}** maliciosas) → "
        f"treino **{ds['train_rows']:,}** / teste **{ds['test_rows']:,}** · "
        f"Vocabulário: **{result['vocab_size']:,}** features · Tempo: **{result['elapsed_sec']}s**"
    )

    # Controle de limiar em tempo real (sem retreinar!)
    threshold = st.slider(
        "Limiar de Decisão (Threshold) em Tempo Real — arraste sem retreinar!",
        min_value=0.05, max_value=0.99, step=0.01, key="threshold",
        help="Nota de corte de 0 a 1: acima dela o sistema bloqueia a URL. Menor = pega mais ataques (+Recall) e gera mais alarmes falsos (+FP).",
    )

    m = compute_metrics(y_test, (probs_test >= threshold).astype(int))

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

    # KPIs principais em grade compacta responsiva
    render_kpi_grid(m, base, focus_keys=None)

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

    # Matriz de Confusão + Curva de Trade-off
    col_cm, col_cv = st.columns(2)
    with col_cm:
        st.subheader("Matriz de Confusão (Teste)")
        st.pyplot(plot_confusion_matrix(m), use_container_width=True)
    with col_cv:
        st.subheader("Trade-off por Limiar (Recall × Precision)")
        st.pyplot(plot_tradeoff_curve(result["curve"], threshold), use_container_width=True)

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
