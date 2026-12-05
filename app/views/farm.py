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

def render():
    config = load_config()
    templates = load_templates()
    
    st.title("🌾 Buyer Dashboard (Портфолио полей)")
    st.markdown("*(Demo data, US imagery)* — Обзор контрактных полей сахарного завода в реальном времени.")
    
    # Верхние метрики (KPIs)
    total_farms = 124
    flagged_farms = int(total_farms * config.get("flagged_share", 0.15))
    checked_farms = int(flagged_farms * 0.8)
    proven_fixes = int(checked_farms * 0.7)
    
    # Расчет Supply at risk (гектары * доля риска * 60 тонн с га)
    hectares_at_risk = flagged_farms * (config.get("pilot_hectares", 2000) / total_farms)
    supply_at_risk_tons = hectares_at_risk * config.get("beet_yield_tons_per_ha", 60)
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Флаг спутника", f"{flagged_farms} полей")
    col2.metric("Проверено дроном", f"{checked_farms} полей")
    col3.metric("Исправления доказаны", f"{proven_fixes} полей")
    col4.metric("Сырье под риском", f"{int(supply_at_risk_tons):,} тонн", delta="Оценка объема", delta_color="inverse")
    
    st.divider()
    
    # Таблица портфолио полей со статусами
    st.subheader("📋 Реестр полей и статусы мониторинга")
    
    # Генерируем демо-данные для 124 полей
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
    st.dataframe(visit_list[["Plot ID", "Hectares", "Status", "Risk Score"]], use_container_width=True)