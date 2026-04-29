import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Configuração da página Web
st.set_page_config(page_title="Dashboard QA - Preditivo", layout="wide")

st.title("📊 Dashboard de Monitoramento Preditivo")
st.markdown("Faça o upload do resultado do JMeter para analisar a saúde da aplicação.")

# 1. Funcionalidade de Upload do CSV
arquivo_upload = st.file_uploader("Envie o novo arquivo .csv do JMeter", type=["csv"])

if arquivo_upload is not None:
    # Ler os novos dados
    df_novo = pd.read_csv(arquivo_upload)
    
    # 2. Verificar se o CSV possui as colunas necessárias
    if 'elapsed' in df_novo.columns and 'success' in df_novo.columns:
        # Pré-processamento igual ao do Colab
        df_novo['success_num'] = df_novo['success'].astype(int)
        X_novo = df_novo[['elapsed', 'success_num']]
        
        try:
            # 3. Carregar o Modelo treinado na Fase 3
            modelo = joblib.load('modelo_anomalia.pkl')
            
            # 4. O modelo analisa linha por linha e classifica
            df_novo['classificacao_ML'] = modelo.predict(X_novo)
            
            # Cálculos das Métricas
            total_req = len(df_novo)
            anomalias = len(df_novo[df_novo['classificacao_ML'] == -1])
            taxa_anomalias = (anomalias / total_req) * 100
            
            st.divider()
            st.subheader("Resultados da Análise de Machine Learning")
            
            # 5. O Alerta Visual (Sinal Vermelho)
            col1, col2, col3 = st.columns(3)
            col1.metric("Total de Requisições", total_req)
            col2.metric("Anomalias Detectadas", anomalias)
            col3.metric("Taxa de Falha/Lentidão", f"{taxa_anomalias:.2f}%")
            
            if taxa_anomalias > 5.0:
                st.error(f"🚨 SINAL VERMELHO: O sistema está instável! A taxa de anomalias ({taxa_anomalias:.2f}%) ultrapassou o limite aceitável de 5%.")
            else:
                st.success(f"✅ SINAL VERDE: O sistema está saudável. Taxa de anomalias ({taxa_anomalias:.2f}%) dentro do aceitável.")
            
            # 6. Bônus: Mostrar gráficos comparando a tendência
            st.divider()
            st.subheader("📈 Análise de Tendência de Latência")
            
            fig, ax = plt.subplots(figsize=(12, 5))
            # Gráfico de dispersão usando o índice como linha do tempo
            sns.scatterplot(x=df_novo.index, y=df_novo['elapsed'], 
                            hue=df_novo['classificacao_ML'], 
                            palette={1: '#1f77b4', -1: '#d62728'}, ax=ax)
            ax.set_title("Comportamento da Aplicação: Normal (Azul) vs Anomalia (Vermelho)")
            ax.set_xlabel("Ordem das Requisições")
            ax.set_ylabel("Latência em ms (elapsed)")
            st.pyplot(fig)
            
        except FileNotFoundError:
            st.error("❌ Arquivo 'modelo_anomalia.pkl' não encontrado. Coloque-o na mesma pasta do arquivo app.py.")
    else:
        st.error("❌ O arquivo CSV não possui o padrão correto. É necessário ter as colunas 'elapsed' e 'success'.")