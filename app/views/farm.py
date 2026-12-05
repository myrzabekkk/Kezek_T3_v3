import streamlit as st
import yaml
import pandas as pd
from pathlib import Path

def load_config():
    config_path = Path("config.yaml")
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {
        "price_per_ha_usd": 5,
        "pilot_hectares": 2000,
        "flagged_share": 0.15,
        "beet_yield_tons_per_ha": 60
    }

def load_templates():
    template_path = Path("app/templates.yaml")
    if template_path.exists():
        with open(template_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {"farmer_alert_template": "Стандартный алерт: поле {plot_id}"}

def load_real_data():
    """Загружает реальные данные из папки app/data/ если они доступны"""
    data_dir = Path("app/data")
    scores_path = data_dir / "scores.csv"
    if scores_path.exists():
        try:
            df = pd.read_csv(scores_path)
            return df
        except Exception:
            pass
    return None

def render():
    config = load_config()
    templates = load_templates()
    
    st.title("🌾 Buyer Dashboard (Портфолио полей)")
    st.markdown("*(Demo data, US imagery)* — Обзор контрактных полей сахарного завода в реальном времени.")
    
    # Попытка подгрузить реальный датасет из папки app/data/
    real_df = load_real_data()
    
    if real_df is not None and not real_df.empty:
        # Используем реальные данные из файлов Tech 2
        df = real_df
        if "Plot ID" not in df.columns and "plot_id" in df.columns:
            df = df.rename(columns={"plot_id": "Plot ID"})
        if "Status" not in df.columns and "status" in df.columns:
            df = df.rename(columns={"status": "Status"})
        if "Hectares" not in df.columns and "hectares" in df.columns:
            df = df.rename(columns={"hectares": "Hectares"})
        if "Risk Score" not in df.columns and "score" in df.columns:
            df = df.rename(columns={"score": "Risk Score"})
            
        total_farms = len(df)
        flagged_farms = int(total_farms * config.get("flagged_share", 0.15))
        checked_farms = int(flagged_farms * 0.8)
        proven_fixes = int(checked_farms * 0.7)
    else:
        # Fallback генерация демо-данных для 124 полей
        total_farms = 124
        flagged_farms = int(total_farms * config.get("flagged_share", 0.15))
        checked_farms = int(flagged_farms * 0.8)
        proven_fixes = int(checked_farms * 0.7)
        
        status_options = ["Clear", "Flagged by satellite", "Checked by drone", "Fix sent", "Fix proven"]
        data = []
        for i in range(1, total_farms + 1):
            status = "Clear"
            if i <= flagged_farms:
                status = "Flagged by satellite"
            if i <= checked_farms:
                status = "Checked by drone"
            if i <= proven_fixes:
                status = "Fix proven"
                
            data.append({
                "Plot ID": f"BEET-FIELD-{i:03d}",
                "Hectares": round(15.5 + (i % 5) * 2.1, 1),
                "Status": status,
                "Risk Score": round(0.1 + (i % 9) * 0.1, 2)
            })
        df = pd.DataFrame(data)

    # Нормализация колонок если они отсутствуют
    if "Plot ID" not in df.columns:
        df["Plot ID"] = [f"FIELD-{i:03d}" for i in range(len(df))]
    if "Hectares" not in df.columns:
        df["Hectares"] = 20.0
    if "Status" not in df.columns:
        df["Status"] = "Clear"
    if "Risk Score" not in df.columns:
        df["Risk Score"] = 0.2

    # Расчет Supply at risk
    hectares_at_risk = flagged_farms * (config.get("pilot_hectares", 2000) / max(total_farms, 1))
    supply_at_risk_tons = hectares_at_risk * config.get("beet_yield_tons_per_ha", 60)
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Флаг спутника", f"{flagged_farms} полей")
    col2.metric("Проверено дроном", f"{checked_farms} полей")
    col3.metric("Исправления доказаны", f"{proven_fixes} полей")
    col4.metric("Сырье под риском", f"{int(supply_at_risk_tons):,} тонн", delta="Оценка объема", delta_color="inverse")
    
    st.divider()
    
    # Таблица портфолио полей со статусами
    st.subheader("📋 Реестр полей и статусы мониторинга")
    
    # Интерактивный выбор поля для просмотра деталей
    selected_plot = st.selectbox("Выберите поле для детального аудита:", df["Plot ID"].tolist())
    
    selected_row = df[df["Plot ID"] == selected_plot].iloc[0]
    
    st.info(f"**Выбранное поле:** {selected_row['Plot ID']} | **Площадь:** {selected_row['Hectares']} га | **Статус:** {selected_row['Status']}")
    
    # Превью сообщения фермеру из templates.yaml
    with st.expander("📲 Превью автоматического сообщения фермеру (на русском)"):
        raw_template = templates.get("farmer_alert_template", "")
        formatted_message = raw_template.format(plot_id=selected_row['Plot ID'])
        st.text_area("Текст для отправки:", value=formatted_message, height=100)

    st.divider()
    
    # Ежедневный план визитов для агрономов
    st.subheader("🚜 План визитов для агрономов на сегодня")
    st.markdown("Ранжированный список полей, куда агроном заедет по пути в рамках своих регулярных поездок (без затрат на логистику Kezek).")
    
    visit_list = df[df["Status"].isin(["Flagged by satellite", "Checked by drone"])].head(5)
    if visit_list.empty:
        visit_list = df.head(5)
    st.dataframe(visit_list[["Plot ID", "Hectares", "Status", "Risk Score"]], use_container_width=True)