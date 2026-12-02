import os
import datetime
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf
from pyts.image import GramianAngularField

# ==============================================================================
# CONFIGURAÇÃO DA PÁGINA E CONSTANTES DO PROJETO
# ==============================================================================
st.set_page_config(
    page_title="Ouro (GC=F) | CNN-LSTM + Gramian Angular Field",
    page_icon="📈",
    layout="wide"
)

JANELA = 6
HORIZONTE_FUTURO = 10
LIMIAR_ALTA = 1.007
MODEL_PATH = "modelo_hibrido_gaf.keras"


# ==============================================================================
# FUNÇÕES AUXILIARES COM CACHE
# ==============================================================================
@st.cache_resource
def carregar_modelo(caminho: str):
    if os.path.exists(caminho):
        return tf.keras.models.load_model(caminho)
    return None


@st.cache_data(ttl=3600)
def baixar_dados_ouro(data_ref: datetime.date) -> pd.DataFrame:
    inicio = data_ref - datetime.timedelta(days=35)
    fim = min(
        data_ref + datetime.timedelta(days=35),
        datetime.date.today() + datetime.timedelta(days=1)
    )
    df_raw = yf.download(
        "GC=F",
        start=inicio.strftime("%Y-%m-%d"),
        end=fim.strftime("%Y-%m-%d"),
        progress=False
    )
    if df_raw.empty:
        return pd.DataFrame()

    if isinstance(df_raw.columns, pd.MultiIndex):
        close = df_raw["Close"]["GC=F"].dropna()
    else:
        close = df_raw["Close"].dropna()

    df = pd.DataFrame({"Close": close})
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


# ==============================================================================
# CABEÇALHO E BARRA LATERAL
# ==============================================================================
st.title("Previsão de Tendência do Ouro (GC=F) com GAF e CNN-LSTM")
st.markdown(
    "Transformação de séries temporais financeiras em imagens **Gramian Angular Field (GAF)** "
    "para classificação binária de tendência em 10 pregões ($P_{t+10} / P_t > 1,007$)."
)

st.sidebar.header("Parâmetros da Análise")
data_selecionada = st.sidebar.date_input(
    "Data de referência (dia t):",
    value=datetime.date(2022, 10, 14),
    min_value=datetime.date(2013, 5, 15),
    max_value=datetime.date.today(),
    help="O conjunto de teste oficial do estudo compreende os pregões de 2022."
)

limiar_prob = st.sidebar.slider(
    "Limiar de decisão do modelo ($P(\\text{Alta})$):",
    min_value=0.30,
    max_value=0.70,
    value=0.50,
    step=0.01
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Aviso Metodológico:** Este dashboard demonstra a codificação visual via GAF e a "
    "inferência da arquitetura híbrida CNN-LSTM. Devido à eficiência informacional do mercado "
    "de ouro em horizontes curtos, os resultados têm finalidade estritamente acadêmica."
)


# ==============================================================================
# CARREGAMENTO DOS DADOS E CONSTRUÇÃO DA JANELA DE 6 PREGÕES
# ==============================================================================
df = baixar_dados_ouro(data_selecionada)

if df.empty:
    st.error("Não foi possível obter cotações do Yahoo Finance (`GC=F`) para o período selecionado.")
    st.stop()

ts_ref = pd.Timestamp(data_selecionada)
df_ate_t = df[df.index <= ts_ref]

if len(df_ate_t) < JANELA:
    st.warning("Não há pregões suficientes antes da data selecionada para formar uma janela de 6 dias.")
    st.stop()

janela_df = df_ate_t.iloc[-JANELA:]
precos_janela = janela_df["Close"].values.astype(np.float32)
datas_janela = janela_df.index
data_efetiva_t = datas_janela[-1]

# Verifica se já existem 10 pregões futuros para confrontar com o resultado real
df_apos_t = df[df.index > data_efetiva_t]
tem_real = len(df_apos_t) >= HORIZONTE_FUTURO

if tem_real:
    preco_t = float(precos_janela[-1])
    preco_t10 = float(df_apos_t.iloc[HORIZONTE_FUTURO - 1]["Close"])
    data_t10 = df_apos_t.index[HORIZONTE_FUTURO - 1]
    razao_real = preco_t10 / preco_t
    classe_real = 1 if razao_real > LIMIAR_ALTA else 0


# ==============================================================================
# TRANSFORMAÇÃO GAF 6x6 E INFERÊNCIA DO MODELO HÍBRIDO
# ==============================================================================
gaf = GramianAngularField(image_size=JANELA, sample_range=(-1, 1), method="summation")
matriz_gaf = gaf.transform(precos_janela.reshape(1, -1))[0]  # shape (6, 6)
entrada_modelo = np.expand_dims(matriz_gaf, axis=(0, -1))    # shape (1, 6, 6, 1)

modelo = carregar_modelo(MODEL_PATH)
if modelo is not None:
    prob_alta = float(modelo.predict(entrada_modelo, verbose=0).ravel()[0])
    pred_classe = 1 if prob_alta >= limiar_prob else 0
else:
    prob_alta = None
    pred_classe = None
    st.warning(
        f"Arquivo `{MODEL_PATH}` não encontrado no diretório atual (`{os.getcwd()}`). "
        "Coloque o arquivo `.keras` na mesma pasta do `app.py` para ativar as predições; "
        "abaixo está a matriz GAF gerada em tempo real."
    )


# ==============================================================================
# PAINEL DE MÉTRICAS E RESULTADO DA PREVISÃO
# ==============================================================================
st.subheader(
    f"Janela Analisada: {datas_janela[0].strftime('%d/%m/%Y')} a {data_efetiva_t.strftime('%d/%m/%Y')}"
)

col_m1, col_m2, col_m3, col_m4 = st.columns(4)

with col_m1:
    st.metric("Fechamento no dia t", f"US$ {precos_janela[-1]:,.2f}")

with col_m2:
    if prob_alta is not None:
        rotulo_pred = "ALTA (1)" if pred_classe == 1 else "BAIXA (0)"
        st.metric("Predição CNN-LSTM", rotulo_pred, f"Prob. Alta: {prob_alta * 100:.1f}%")
    else:
        st.metric("Predição CNN-LSTM", "Modelo ausente")

with col_m3:
    st.metric("Baseline Majoritário", "BAIXA (0)", "59,92% no teste")

with col_m4:
    if tem_real:
        rotulo_real = "ALTA (1)" if classe_real == 1 else "BAIXA (0)"
        var_pct = (razao_real - 1.0) * 100.0
        st.metric(
            f"Real em {data_t10.strftime('%d/%m/%Y')} (t+10)",
            rotulo_real,
            f"{var_pct:+.2f}%"
        )
    else:
        st.metric("Resultado Real (t+10)", "Aguardando pregões")

if tem_real and pred_classe is not None:
    if pred_classe == classe_real:
        st.success(
            f"Acerto na janela selecionada: o modelo previu **{'ALTA' if pred_classe == 1 else 'BAIXA'}** "
            f"e a variação real em 10 pregões foi de **{(razao_real - 1) * 100:+.2f}%**."
        )
    else:
        st.error(
            f"Erro na janela selecionada: o modelo previu **{'ALTA' if pred_classe == 1 else 'BAIXA'}**, "
            f"mas a variação real em 10 pregões foi de **{(razao_real - 1) * 100:+.2f}%**."
        )

st.markdown("---")


# ==============================================================================
# GRÁFICOS LADO A LADO: SÉRIE 1D VS. IMAGEM GAF 2D
# ==============================================================================
col_g1, col_g2 = st.columns(2)

with col_g1:
    st.markdown("#### 1. Série Temporal Numérica (6 Pregões)")
    fig1, ax1 = plt.subplots(figsize=(6, 4.2))
    labels_dias = [d.strftime("%d/%m") for d in datas_janela]
    ax1.plot(labels_dias, precos_janela, marker="o", linewidth=2.5, markersize=8, color="#1f77b4")
    for idx, val in enumerate(precos_janela):
        ax1.annotate(
            f"{val:.1f}",
            (labels_dias[idx], val),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9
        )
    ax1.set_ylabel("Preço de Fechamento (USD)")
    ax1.set_xlabel("Data do Pregão")
    ax1.grid(True, linestyle="--", alpha=0.4)
    st.pyplot(fig1)
    plt.close(fig1)

with col_g2:
    st.markdown("#### 2. Matriz Gramian Angular Field (GAF 6×6)")
    fig2, ax2 = plt.subplots(figsize=(6, 4.2))
    im = ax2.imshow(matriz_gaf, cmap="rainbow", origin="lower", vmin=-1, vmax=1)
    for i in range(JANELA):
        for j in range(JANELA):
            ax2.text(
                j, i, f"{matriz_gaf[i, j]:.2f}",
                ha="center", va="center", color="black", fontsize=8
            )
    ax2.set_xticks(range(JANELA))
    ax2.set_yticks(range(JANELA))
    ax2.set_xticklabels(labels_dias, fontsize=8)
    ax2.set_yticklabels(labels_dias, fontsize=8)
    ax2.set_xlabel("Índice Temporal j")
    ax2.set_ylabel("Índice Temporal i")
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    st.pyplot(fig2)
    plt.close(fig2)


# ==============================================================================
# JUSTIFICATIVA TEÓRICA E CONCLUSÕES EXPERIMENTAIS
# ==============================================================================
with st.expander("Justificativa Teórica e Conclusões Experimentais", expanded=True):
    st.markdown("""
    * **Codificação Polar e GAF:** A janela de 6 pregões é reescalonada para $[-1, 1]$ e convertida em coordenadas polares ($\\phi_i = \\arccos(\\tilde{x}_i)$). A matriz GAF calcula $\\cos(\\phi_i + \\phi_j)$, preservando a evolução temporal na diagonal principal e as correlações cruzadas fora dela.
    * **Arquitetura Híbrida (CNN-LSTM):** Camadas convolucionais (`Conv2D`) extraem padrões espaciais locais da matriz 2D, enquanto a camada recorrente (`LSTM`) modela dependências sequenciais sobre os mapas de características antes da saída sigmoide.
    * **Achado Empírico:** Sob protocolo cronológico estrito (sem embaralhamento de janelas sobrepostas e com embargo de 10 dias entre partições), o ROC-AUC permanece próximo de $0,50$ e nenhum modelo supera o baseline majoritário ($59,92\\%$), evidenciando que a alta acurácia reportada na literatura ($78,82\\%$) depende de vazamento temporal ou ausência de embargo.
    """)