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
    tab_flow, tab_concepts, tab_quiz = st.tabs([
        "📖 Como funciona",
        "🔑 Conceitos-chave",
        "🧠 Teste seu entendimento",
    ])

    with tab_flow:
        st.markdown(
            """
            ### O problema real que estamos resolvendo
            Uma equipe de segurança recebe milhares de links suspeitos por dia (e-mails, mensagens, proxies).
            Em vez de escrever regras manuais infinitas (`se tem "banco" e ".ru", bloqueie`), ensinamos um modelo de **Machine Learning** a reconhecer padrões na base Kaggle (**~406 mil URLs únicas**, ~15% maliciosas e ~85% legítimas). Para rodar rápido na nuvem, o app usa uma **amostra aleatória de 50k URLs** por padrão (ajustável até 150k).

            ### O que acontece quando você clica em um Preset?
            1. **Limpeza dos dados:** colocamos tudo em minúsculas, tiramos `http://`, `https://` e `www.` (evitando atalhos artificiais — na Demo 2 veremos que na base PhiUSIIL **100%** dos sites legítimos têm `https://` contra **48,7%** dos de phishing!) e removemos URLs duplicadas (para o modelo não "colar" na prova).
            2. **Separação Treino × Teste (80% / 20%):** o modelo **estuda** com 80% das URLs e faz uma **prova final** nos 20% que nunca viu.
            3. **Texto → Números (TF-IDF):** computadores não leem texto; transformamos cada URL em uma lista de números indicando quais palavras ou pedaços de letras aparecem nela.
            4. **Decisão e Risco (0% a 100%):** a **Regressão Logística** soma o peso de cada pedaço encontrado e calcula a chance da URL ser maliciosa. Se passar do **Limiar (Threshold)**, o sistema bloqueia.

            ### Roteiro sugerido para testar na página
            - Clique no **Preset 1 (Base):** note a acurácia linda (~94–96%), mas olhe quantos ataques reais passaram (**FN**) e o **Recall** baixo.
            - Clique no **Preset 2 (+ Balanceado):** o Recall sobe forte, mas os alarmes falsos (**FP**) também sobem.
            - Clique no **Preset 3 (+ N-gramas 2–4 chars):** trocar palavras inteiras por pedaços de letras faz o Recall saltar acima de 90%.
            - Arraste o **Limiar**, inspecione os pedaços gerados no **Testador Ao Vivo** (compare `word` vs `char`!) e tente testar URLs reais ou inventadas.
            - **Ponte para a Demo 2:** mesmo com Recall > 90% (95,3% na base completa), será que esse modelo sobrevive a URLs de *outra origem e outra época*? A Demo 2 testa exatamente isso!
            """
        )

    with tab_concepts:
        st.markdown(
            """
            - **Dataset e Rótulo (*label*):** o *dataset* é a tabela de exemplos históricos; o *rótulo* é o gabarito de cada linha (`1 = maliciosa`, `0 = legítima`).
            - **Treino vs Teste (e Duplicatas):** *Treino* são os exercícios com gabarito que o modelo estuda; *Teste* é a prova final com links inéditos. Se houver duplicatas caindo nos dois lados (*data leakage*), o modelo "cola na prova" e a nota fica artificialmente alta.
            - **Acurácia e Baseline preguiçoso (a armadilha!):** *Baseline* é a referência mínima para comparar um modelo. Como ~85% dos links são legítimos, um modelo "preguiçoso" que responde *legítimo* para tudo já tira **~85% de acurácia** sem pegar um único ataque.
            - **Recall (prioridade em segurança):** responde *"dos ataques reais que existiam, quantos o alarme conseguiu pegar?"*.
              - **Falso Negativo (FN):** ataque real que o modelo liberou *(o alarme não tocou com o ladrão dentro)*.
            - **Precision (saúde do SOC):** responde *"de todos os alarmes que tocaram, quantos eram ataque de verdade?"*.
              - **Falso Positivo (FP):** site legítimo bloqueado por engano *(o alarme tocou à toa, gerando trabalho inútil e frustrando usuários)*.
            - **F1-Score:** média harmônica entre Precision e Recall. Diferente da média comum, ela despenca para perto de zero se **qualquer um dos dois** for muito ruim.
            - **TF-IDF (`word` vs `char`):** técnica que transforma texto em números dando peso maior a termos raros e característicos.
              - `word` lê palavras inteiras — falha fácil quando o atacante escreve `paypa1` ou `amaz0n`.
              - `char` (2–4) fatia a URL em pedaços de 2 a 4 letras (`pa`, `ay`, `pa1`, `ogin`, `/wp-`), capturando disfarces e padrões de phishing.
            - **Regressão Logística (pesos, intercepto e log-odds):** algoritmo transparente que soma um **intercepto** (viés base) com o **peso** de cada pedaço encontrado (positivo = puxa para malicioso; negativo = puxa para legítimo) em uma escala matemática (*log-odds*) convertida em probabilidade de 0% a 100%.
            - **`class_weight="balanced"` e Limiar (*Threshold*):** dois jeitos de dizer que *deixar passar um ataque dói mais que um alarme falso*. Sempre existe um **trade-off**: subir Recall quase sempre traz mais FP.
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
        "Escolha um Preset abaixo ou abra **⚙️ Personalizar Parâmetros**."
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

    # Presets no topo + Guia de Estudo + Glossário (on_click evita duplo rerun e "fantasma" dos botões!)
    p1, p2, p3, p4, p5 = st.columns([1.15, 1.2, 1.4, 1.15, 0.95])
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
            help="Ativa class_weight='balanced' para dar mais peso aos ataques durante o treino.",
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
    with p4:
        if st.button("📘 Guia de Estudo", key="btn_guide_d1", use_container_width=True, help="Abre resumo dos conceitos + perguntas com respostas ocultas."):
            show_study_guide()
    with p5:
        show_glossary = st.toggle("Glossário", key="toggle_glossary", value=False, help="Mostra um resumo dos 8 termos principais usados nesta demo.")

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

    # KPIs principais em grade compacta responsiva (2x3 no mobile, 3x2 no tablet, 6x1 no desktop)
    st.markdown(
        f"""
        <div class="kpi-grid">
          <div class="kpi-card" title="Total de acertos / tudo. Dizer 'legítimo' para tudo já dá ~85%!">
            <div class="kpi-lbl">Acurácia</div>
            <div class="kpi-val accent">{m['accuracy']:.1%}</div>
            <div class="kpi-sub">Baseline preguiçoso: {base['accuracy']:.1%}</div>
          </div>
          <div class="kpi-card" title="Dos ataques reais no teste, quantos % o modelo conseguiu pegar.">
            <div class="kpi-lbl">Recall</div>
            <div class="kpi-val good">{m['recall']:.1%}</div>
            <div class="kpi-sub">Ataques reais pegos</div>
          </div>
          <div class="kpi-card" title="Dos alertas disparados, quantos % eram ataque de verdade.">
            <div class="kpi-lbl">Precision</div>
            <div class="kpi-val">{m['precision']:.1%}</div>
            <div class="kpi-sub">Alertas que eram reais</div>
          </div>
          <div class="kpi-card" title="Média harmônica entre Precision e Recall — despenca se qualquer um dos dois for muito baixo.">
            <div class="kpi-lbl">F1-Score</div>
            <div class="kpi-val">{m['f1']:.1%}</div>
            <div class="kpi-sub">Equilíbrio Prec × Rec</div>
          </div>
          <div class="kpi-card" title="Ataques reais que o modelo liberou por engano (Falsos Negativos).">
            <div class="kpi-lbl">Passaram (FN)</div>
            <div class="kpi-val bad">{m['fn']:,}</div>
            <div class="kpi-sub">Ataques não detectados</div>
          </div>
          <div class="kpi-card" title="Sites legítimos bloqueados por engano (Falsos Positivos).">
            <div class="kpi-lbl">Falsos (FP)</div>
            <div class="kpi-val warn">{m['fp']:,}</div>
            <div class="kpi-sub">Alarmes falsos no SOC</div>
          </div>
        </div>
        """,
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
