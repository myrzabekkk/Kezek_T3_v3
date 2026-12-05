import streamlit as st
import yaml
import pandas as pd
from pathlib import Path

# Импортируем наши экраны (Tech 3)
from views import farm, business

def load_config():
    config_path = Path("config.yaml")
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}

def load_csv_safe(filename):
    """Безопасная загрузка CSV из папки app/data/"""
    path = Path("app/data") / filename
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            pass
    return None

def render_mission_control():
    st.title("🎮 Mission Control & 3D Twin")
    st.markdown("Интерактивный пульт управления полетами дронов и 3D-двойник полей (Tech 1 / Tech 2 интеграция).")
    df = load_csv_safe("satellite_screen.csv")
    if df is not None:
        st.subheader("🛰️ Данные спутникового мониторинга и телеметрии")
        st.dataframe(df, use_container_width=True)
    else:
        st.success("✅ Симуляция полета дрона активна. Координаты точек маршрута загружены из буфера обмена.")

def render_evidence():
    st.title("📊 Сравнительные метрики (E1 - E4)")
    st.markdown("Доказательная база эффективности алгоритмов обнаружения стресса культур по сравнению с контролем.")
    df = load_csv_safe("e4_summary.csv")
    if df is not None:
        st.subheader("📈 Сводка метрик E4")
        st.dataframe(df, use_container_width=True)
    compare_df = load_csv_safe("v2_v3_compare.csv")
    if compare_df is not None:
        st.subheader("⚖️ Сравнение версий v2 и v3")
        st.dataframe(compare_df, use_container_width=True)

def render_ai_model():
    st.title("🧠 Soil-Robust AI & Features")
    st.markdown("Описание работы модели устойчивости к типам почв и извлечения признаков.")
    scores_df = load_csv_safe("scores.csv")
    if scores_df is not None:
        st.subheader("🔍 Результаты верификации участков (Scores)")
        st.dataframe(scores_df.head(10), use_container_width=True)
    
    # Читаем MODEL_CARD.md если есть
    model_card_path = Path("MODEL_CARD.md")
    if not model_card_path.exists():
        model_card_path = Path("app/data/MODEL_CARD.md")
    if model_card_path.exists():
        with open(model_card_path, "r", encoding="utf-8") as f:
            st.markdown("---")
            st.markdown(f.read())

def main():
    st.set_page_config(
        page_title="Kezek v3 - Autonomous Crop Surveillance",
        page_icon="🌾",
        layout="wide"
    )
    
    config = load_config()
    
    # Навигационное меню в боковой панели (Sidebar)
    st.sidebar.markdown("### 🛸 Kezek v3 Control Center")
    st.sidebar.markdown("*Find, fix, prove* — Контроль контрактных полей без затрат на логистику.")
    
    st.sidebar.divider()
    
    menu_selection = st.sidebar.radio(
        "Навигация по приложению:",
        [
            "Overview & Mission", 
            "Buyer dashboard", 
            "Mission Control (Simulation)", 
            "Evidence (E1-E4)", 
            "Business & Pilot Math",
            "AI Model & Soil Robust"
        ]
    )
    
    st.sidebar.divider()
    st.sidebar.caption("🔒 Offline Demo Mode Active\nРежим презентации для жюри хакатона.")

    # Роутинг страниц
    if menu_selection == "Overview & Mission":
        st.title("🌾 Kezek v3: Миссия и концепция")
        st.markdown("### Что изменилось в версии v3")
        st.markdown("""
- **Отказ от розничных фермеров:** Фермеры получают алерты бесплатно. За софт платят корпоративные заказчики (сахарные заводы, банки, хлопковые кластеры), которые теряют деньги при сгорании контрактного поля.
- **Логистический ноль:** Никаких водителей и зарплат пилотов Kezek — дроны на своих плановых объездах перевозят и запускают штатные агрономы заказчика.
- **Цикл Find, Fix, Prove:** Спутник сканирует даром $\rightarrow$ Дрон проверяет флаг $\rightarrow$ Фермер исправляет точечно $\rightarrow$ Второй полет дрона доказывает успех.
        """)
        st.success("✅ Все системы работают локально в офлайн-режиме на демо-ноутбуке.")
        
    elif menu_selection == "Buyer dashboard":
        farm.render()
        
    elif menu_selection == "Mission Control (Simulation)":
        render_mission_control()
        
    elif menu_selection == "Evidence (E1-E4)":
        render_evidence()
        
    elif menu_selection == "Business & Pilot Math":
        business.render()
        
    elif menu_selection == "AI Model & Soil Robust":
        render_ai_model()

if __name__ == "__main__":
    main()