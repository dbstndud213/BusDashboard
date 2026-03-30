import streamlit as st
import numpy as np
import joblib
import datetime
import os
import requests

# 1. 24시간제 커스텀 시간 함수
def get_custom_time():
    now = datetime.datetime.now()
    hour = now.hour
    if hour == 0: hour = 24
    return f"{hour:02d}:{now.minute:02d}:{now.second:02d}"

# 2. AI 모델 불러오기
@st.cache_resource
def load_model():
    current_folder = os.path.dirname(os.path.abspath(__file__))
    file_name = 'bus_danger_model.pkl'
    file_path = os.path.join(current_folder, file_name)
    return joblib.load(file_path)

model = load_model()

# 3. 부천시 실시간 강수량 API 호출 함수
@st.cache_data(ttl=600)  # 실시간 날씨 10분마다 갱신
def get_realtime_rainfall():
    # 부천시 소사구 인근 위도(lat) / 경도(lon)
    lat = 37.485
    lon = 126.795
    url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=precipitation&timezone=Asia/Seoul"

    try:
        response = requests.get(url)    # 서버에 날씨 데이터 요청
        data = response.json()          # C++의 nlohmann/json 처럼 알아서 피싱함
        rain = data['current']['precipitation']
        return float(rain)
    except Exception as e:
        # 인터넷이 끊겼을 때 프로그램이 죽지 않도록 예외 처리
        return 0.0

# UI 구성
st.title("AI 다중 노선 관제 대시보드")
st.markdown("---")

st.sidebar.header("관제 설정 및 센서 데이터")

# API에서 가져온 진짜 날씨 (읽기 전용 전광판 역할)
realtime_rain = get_realtime_rainfall()
st.sidebar.markdown(f"현재 부천시 소사구 강수량: {realtime_rain} mm")

if realtime_rain > 0:
    st.sidebar.info("실제 부천 지역에 비가 내리고 있습니다.")
else:
    st.sidebar.success("실제 부천 지역은 맑습니다.")

st.sidebar.markdown("---")

# 시뮬레이션 설정 창
st.sidebar.header("AI 시뮬레이터")
bus_routes = ['55번', '55-1번', '56-1번', '56-2번', '57번', '57-1번']
selected_bus = st.sidebar.selectbox("관제할 노선을 선택하세요", bus_routes)

# 슬라이더 값 입력
passengers = st.sidebar.slider("현재 탑승객 수(명)", 0, 150, 50)

# 기본값은 현재 날씨로 세팅하되, 사용자가 마음대로 조작할 수 있는 시뮬레이션 변수
simulated_rain = st.sidebar.number_input("가상 강수량 입력(mm)", 0.0, 200.0, float(realtime_rain))

# 메인 화면 구성
st.subheader(f"[{selected_bus}] 실시간 모니터링 현황")

current_time = get_custom_time()
st.info(f"마지막 업데이트: {current_time}")

if st.sidebar.button("AI 지연 확률 분석 시작"):
    input_data = np.array([[passengers, simulated_rain]])
    danger_prob = model.predict_proba(input_data)[0][1] * 100
    status = model.predict(input_data)[0]

    if status == 1:
        st.error(f"{selected_bus} 지연 경보 (위험도: {danger_prob:.1f}%)")
        st.write("해당 노선의 배차 간격을 조정하고, 정류장 전광판에 지연 안내를 송출하세요.")
    else:
        st.success(f"{selected_bus} 정상 운행 중 (위험도: {danger_prob:.1f}%)")
        st.write("특이사항 없이 순조롭게 운행되고 있습니다.")
