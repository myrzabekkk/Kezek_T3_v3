import streamlit as st
import yaml
from pathlib import Path

# Импортируем наши экраны (Tech 3)
from views import farm, business

def load_config():
    config_path = Path("config.yaml")
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}

def run_stub(title):
    st.title(title)
    st.info("⚠️ Модуль разрабатывается коллегами по команде (Tech 1 / Tech 2). Скоро здесь появится интеграция с симуляцией и почвоустойчивым AI.")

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
        * **Отказ от розничных фермеров:** Фермеры получают алерты бесплатно. За софт платят корпоративные заказчики (сахарные заводы, банки, хлопковые кластеры), которые теряют деньги при сгорании контрактного поля.
        * **Логистический ноль:** Никаких водителей и зарплат пилотов Kezek — дроны на своих плановых объездах перевозят и запускают штатные агрономы заказчика.
        * **Цикл Find, Fix, Prove:** Спутник сканирует даром $\rightarrow$ Дрон проверяет флаг $\rightarrow$ Фермер исправляет точечно $\rightarrow$ Второй полет дрона доказывает успех.
        """)
        st.success("✅ Все системы работают локально в офлайн-режиме на демо-ноутбуке.")
        
    elif menu_selection == "Buyer dashboard":
        # Вызываем Buyer Dashboard из app/views/farm.py
        farm.render()
        
    elif menu_selection == "Mission Control (Simulation)":
        run_stub("🎮 Mission Control & 3D Twin")
        
    elif menu_selection == "Evidence (E1-E4)":
        run_stub("📊 Сравнительные метрики (E1 - E4)")
        
    elif menu_selection == "Business & Pilot Math":
        # Вызываем бизнес-страницу из app/views/business.py
        business.render()
        
    elif menu_selection == "AI Model & Soil Robust":
        run_stub("🧠 Soil-Robust AI & Features")

if __name__ == "__main__":
    main()