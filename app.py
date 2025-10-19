import streamlit as st

import os

import json

from PIL import Image

import pandas as pd

from datetime import datetime, timedelta

import shutil



import google.generativeai as genai

from dotenv import load_dotenv



# -----------------------------

# HealthPop - Streamlit Prototype

# -----------------------------



load_dotenv()

try:

    api_key = os.getenv("GEMINI_API_KEY")

    if api_key:

        genai.configure(api_key=api_key)

    else:

        pass

except Exception:

    pass



USERS_DB = "users.json"

ANNOUNCEMENTS_DB = "announcements.json" # 🌟 공지사항 파일

FOOD_ANALYZE_MODEL = "gemini-2.5-flash"

PLAN_GENERATE_MODEL = "gemini-2.5-pro"



# -----------------------------

# Helpers: user and announcement store

# -----------------------------



def load_users():

    if not os.path.exists(USERS_DB):

        default_users = {"_admin": {"password": "0000"}}

        save_users(default_users)

        return default_users

       

    with open(USERS_DB, "r", encoding="utf-8") as f:

        try:

            content = f.read()

            users = json.loads(content) if content else {}

            if "_admin" not in users or "password" not in users.get("_admin", {}):

                users["_admin"] = {"password": "0000"}

                save_users(users)

            return users

        except (json.JSONDecodeError, Exception):

            return {"_admin": {"password": "0000"}}



def save_users(users):

    def default_serializer(obj):

        if isinstance(obj, datetime):

            return obj.isoformat()

        raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")



    with open(USERS_DB, "w", encoding="utf-8") as f:

        json.dump(users, f, ensure_ascii=False, indent=2, default=default_serializer)



# 🌟 NEW: 공지사항 로드/저장 헬퍼 함수

def load_announcement():

    if not os.path.exists(ANNOUNCEMENTS_DB):

        return None

    with open(ANNOUNCEMENTS_DB, "r", encoding="utf-8") as f:

        try:

            return json.load(f)

        except json.JSONDecodeError:

            return None



def save_announcement(content):

    announcement = {

        'content': content,

        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M")

    }

    with open(ANNOUNCEMENTS_DB, "w", encoding="utf-8") as f:

        json.dump(announcement, f, ensure_ascii=False, indent=2)



# -----------------------------

# 🌟 연령별 일일 권장 영양소 (로직 동일)

# -----------------------------

def get_daily_requirements(age):

    """나이를 기반으로 일일 권장 영양소 섭취량을 반환합니다 (표준 가이드라인 기준)."""

   

    if 13 <= age <= 18:

        # 청소년기 (성장 및 활동량 고려)

        return {

            "권장 연령대": "13-18세 (청소년)",

            "칼로리(kcal)": "2400~2700",

            "단백질(g)": "60~70",

            "탄수화물(g)": "330~370",

            "지방(g)": "50~60",

            "당류 제한(g)": "< 50 (총 칼로리의 10% 미만)",

            "나트륨 제한(mg)": "< 2000",

            "주요 무기질(예: 칼슘)": "800~1000 mg"

        }

    elif 19 <= age <= 64:

        # 성인기

        return {

            "권장 연령대": "19-64세 (성인)",

            "칼로리(kcal)": "2000~2500",

            "단백질(g)": "55~65",

            "탄수화물(g)": "280~350",

            "지방(g)": "45~55",

            "당류 제한(g)": "< 50",

            "나트륨 제한(mg)": "< 2000",

            "주요 무기질(예: 철분)": "10~12 mg"

        }

    else:

        # 기타 연령대 (어린이, 노년층 등)

        return {

            "권장 연령대": "일반/기타 연령",

            "칼로리(kcal)": "1800~2200",

            "단백질(g)": "50~60",

            "탄수화물(g)": "250~300",

            "지방(g)": "40~50",

            "당류 제한(g)": "< 50",

            "나트륨 제한(mg)": "< 2000",

            "주요 무기질(예: 비타민 D)": "10 μg"

        }



# -----------------------------

# 🌟 NEW: 사용자 분석 및 권장량 저장

# -----------------------------

def _parse_nutrient_value(value_str):

    """'2400~2700', '< 50' 같은 문자열을 평균 숫자 값으로 변환"""

    clean_str = str(value_str).replace("<", "").replace(">", "").strip().split()[0]

   

    if "~" in clean_str:

        parts = clean_str.split("~")

        try:

            return (float(parts[0]) + float(parts[1])) / 2

        except (ValueError, IndexError):

            return 0

    else:

        try:

            return float(clean_str)

        except (ValueError, IndexError):

            return 0



def calculate_and_save_recommendations(age):

    """회원가입 시 사용자의 나이를 기반으로 권장 영양소를 계산하여 dict로 반환"""

    daily_reqs = get_daily_requirements(age)

   

    recommendations = {

        "calories_kcal": _parse_nutrient_value(daily_reqs.get("칼로리(kcal)", "0")),

        "protein_g": _parse_nutrient_value(daily_reqs.get("단백질(g)", "0")),

        "carbs_g": _parse_nutrient_value(daily_reqs.get("탄수화물(g)", "0")),

        "fat_g": _parse_nutrient_value(daily_reqs.get("지방(g)", "0")),

        "sugar_g_limit": _parse_nutrient_value(daily_reqs.get("당류 제한(g)", "0")),

        "sodium_mg_limit": _parse_nutrient_value(daily_reqs.get("나트륨 제한(mg)", "0"))

    }

    return recommendations





# -----------------------------

# 1. Gemini 기반 이미지 분석 (로직 동일)

# -----------------------------



def analyze_food_image(image):

    prompt = """

    당신은 전문 영양사입니다. 이 음식 사진을 보고 구성과 영양소 정보를 **매우 정확하게** 분석해줘.

    결과는 오직 JSON 형식으로만 작성해줘:

    {

        "음식명": "주요 음식 및 재료 포함 (예: 닭가슴살 샐러드, 현미밥)",

        "예상 칼로리(kcal)": 0.0,

        "단백질(g)": 0.0,

        "탄수화물(g)": 0.0,

        "지방(g)": 0.0,

        "당류(g)": 0.0,

        "나트륨(mg)": 0.0,

        "추가 설명": "음식의 양과 구성에 대한 간략한 평가 및 조언"

    }

    모든 수치(칼로리, g, mg)는 숫자로만, 단위 없이 입력해야 해. 분량을 고려하여 현실적인 예측값을 제공해야 합니다.

    """

    if not os.getenv("GEMINI_API_KEY"):

         return json.dumps({"음식명": "API 키 없음", "추가 설명": "AI 분석 불가"})

         

    try:

        model = genai.GenerativeModel(FOOD_ANALYZE_MODEL)

        response = model.generate_content([prompt, image])

        return response.text

    except Exception as e:

        return json.dumps({

            "음식명": "분석 실패",

            "예상 칼로리(kcal)": 0.0, "단백질(g)": 0.0, "탄수화물(g)": 0.0,

            "지방(g)": 0.0, "당류(g)": 0.0, "나트륨(mg)": 0.0,

            "추가 설명": f"AI 분석 요청 실패: {e}"

        })



# -----------------------------

# 2. Gemini 기반 N일 식단 생성 (로직 수정)

# -----------------------------



def generate_diet_plan(period, meals_per_day, goals, difficulty, exclusions, health_info, custom_request, recommendations, mode="GOAL"):

    """N일간의 식단 계획을 AI로 생성합니다. 건강 정보, 알러지, 사용자 요청 및 끼니 수를 반영합니다."""

   

    health_str = f"나이: {health_info['age']}세, 키: {health_info['height']}cm, 몸무게: {health_info['weight']}kg, 병력/특이사항: {health_info['conditions']}"

    # 🌟 권장 섭취량 정보를 JSON 문자열로 변환

    rec_str = json.dumps(recommendations, ensure_ascii=False)

   

    # 🌟 끼니 수에 따라 meal list 동적으로 결정 (1끼~10끼)

    meals_list = [f'끼니 {i+1}' for i in range(meals_per_day)]

    meals_str = "/".join(meals_list)

   

    # 🌟 AI 프롬프트에 개인 맞춤 권장 섭취량 정보 추가

    base_rules = f"""

    당신은 **최고 수준의 맞춤형 전문 영양사**입니다. 당신의 임무는 사용자의 **건강과 요청을 절대적으로 우선**하는 완벽한 식단을 제공하는 것입니다. 오류는 용납되지 않습니다.

    사용자 정보: {health_str}

    사용자의 일일 권장 섭취량 (참고용): {rec_str}

   

    **필수 준수 사항 (모든 모드에 절대적으로 적용):**

    1. **건강 최우선 (연령 및 권장량 반영):** 사용자의 나이({health_info['age']}세), 건강 정보, 그리고 '일일 권장 섭취량'을 **가장 먼저, 그리고 철저히 반영**하여 식단을 제안해야 합니다.

    2. **난이도/다양성:** 식단의 준비 난이도는 '{difficulty}' 수준에 **정확히 부합**해야 합니다. {period}일 전체에 걸쳐 메뉴의 **중복을 최소화**하여 식단이 물리지 않도록 **매우 다양한** 메뉴를 제시해야 합니다.

    3. **제외 항목:** 다음 재료/음식은 **어떤 경우에도 절대 포함되어서는 안 됩니다**: {exclusions if exclusions else '없음'}. 위반 시 식단 전체가 무효화됩니다.

    """

   

    if mode == "GOAL":

        goal_str = json.dumps(goals)

        prompt = f"""

        {base_rules}

       

        **영양 목표 기반 식단 생성 임무:**

        사용자의 목표: 총 {period}일 동안 아래 일일 영양 목표를 **단 1g의 오차도 없다는 각오로 최대한 엄격하게** 달성하는 식단을 짜주세요.

        - 일일 목표 (JSON): {goal_str}

        - 특별 요청: {custom_request if custom_request else '특별한 요청 사항 없음.'}

        **지시:** 모든 메뉴는 목표 달성에 최적화되어야 하며, 특별 요청은 목표 준수를 해치지 않는 선에서만 고려되어야 합니다.

        """

    else: # mode == "FREE"

        prompt = f"""

        {base_rules}



        **자유 요청 기반 식단 생성 임무:**

        사용자의 목표: 총 {period}일 동안 **영양 목표(Goal)는 완전히 무시**하고 오직 다음의 **특별 요청 사항에 100% 맞춰** 식단을 짜주세요.

        - 특별 요청: {custom_request if custom_request else '구체적인 요청을 명시해야 합니다. 요청이 없을 경우 식단 생성이 불가능함을 명시합니다.'}

        **지시:** 요청 사항이 식단의 **유일한 기준**입니다. 요청 사항(예: 편의점 음식) 내에서 **가장 건강한 선택**을 유도하는 전문성을 보여주십시오.

        """

   

    # 🌟 동적 JSON meals 예시 생성

    json_meals_example = ",\n".join([f'         "{meal}": "메뉴 (예: 메뉴와 구체적인 양)"' for meal in meals_list])



    # 공통 JSON 형식 지시

    prompt += f"""

   

    **최종 출력 규칙 (반드시 준수):**

    1. 총 {period}일 치 식단을 생성해야 합니다.

    2. 매일 '{meals_str}' ({meals_per_day}끼)를 포함해야 합니다. JSON의 'meals' 키는 **선택된 끼니({meals_per_day}끼)만** 포함해야 합니다.

    3. '식단'은 구체적인 메뉴와 **정확한 양(g, ml)**을 포함해야 합니다. 애매한 표현은 허용되지 않습니다.

    4. 결과는 오직 JSON 배열 형식으로만 작성해야 합니다. 추가 설명, 인사말 등 어떤 텍스트도 JSON 외부에는 포함하지 마십시오.

   

    JSON 형식:

    [

      {{

        "day": 1,

        "date": "YYYY-MM-DD",

        "meals": {{

{json_meals_example}

        }}

      }},

      // ... {period}일까지 반복

    ]

    """

   

    if not os.getenv("GEMINI_API_KEY"):

         return None



    try:

        model = genai.GenerativeModel(PLAN_GENERATE_MODEL)

        response = model.generate_content(prompt)

        return response.text

    except Exception:

        return None



# -----------------------------

# 3. 영양소 합계 계산 헬퍼 (로직 동일)

# -----------------------------



def calculate_average_nutrients(daily_plans):

    """생성된 식단 계획의 일일 평균 영양소 총합을 계산합니다."""

   

    return {

        "경고": "AI가 메뉴만 생성하여 정확한 총합 계산 불가",

        "참고": "식단이 목표 기반일 경우, 목표치를 달성하도록 설계됨"

    }



# -----------------------------

# User authentication & Deletion & Update

# -----------------------------



if 'users_data' not in st.session_state:

    st.session_state['users_data'] = load_users()

if 'logged_in' not in st.session_state:

    st.session_state['logged_in'] = False

    st.session_state['user'] = None

if 'auth_mode_radio' not in st.session_state:

    st.session_state['auth_mode_radio'] = '로그인'





def signup(username, password, height, weight, conditions, age):

    if username in st.session_state['users_data']:

        return False, '이미 존재하는 아이디입니다.'

    if username == '_admin':

        return False, '사용할 수 없는 아이디입니다.'

   

    recommendations = calculate_and_save_recommendations(age)

   

    st.session_state['users_data'][username] = {

        'password': password,

        'height': height,

        'weight': weight,

        'health_conditions': conditions,

        'age': age,

        'recommended_nutrients': recommendations,

        'plan': None,

        'diet': {},

        'joined': datetime.now().isoformat()

    }

    save_users(st.session_state['users_data'])

    return True, '회원가입이 완료되었습니다.'



def login(username, password):

    u = st.session_state['users_data'].get(username)

    if not u:

        return False, '등록되지 않은 사용자입니다.'

    if u.get('password') != password:

        return False, '비밀번호가 일치하지 않습니다.'

    st.session_state['logged_in'] = True

    st.session_state['user'] = username

    return True, '로그인 성공!'



def admin_login(password):

    admin_pass = st.session_state['users_data'].get('_admin', {}).get('password')

    if password == admin_pass:

        st.session_state['logged_in'] = True

        st.session_state['user'] = 'admin'

        return True, '관리자 로그인 성공!'

    return False, '관리자 비밀번호가 일치하지 않습니다.'



def logout():

    st.session_state['logged_in'] = False

    st.session_state['user'] = None

    st.session_state.pop('confirm_delete', None)

    st.rerun()



def delete_account(username):

    if username in st.session_state['users_data']:

        del st.session_state['users_data'][username]

        save_users(st.session_state['users_data'])

        st.session_state['logged_in'] = False

        st.session_state['user'] = None

        st.session_state.pop('confirm_delete', None)

        st.success("계정이 성공적으로 삭제되었습니다. 이용해 주셔서 감사합니다.")

        st.rerun()

    else:

        st.error("사용자를 찾을 수 없습니다.")



# 🌟 NEW: 관리자용 사용자 삭제 함수

def admin_delete_user(username_to_delete):

    if username_to_delete in st.session_state['users_data'] and username_to_delete != '_admin':

        del st.session_state['users_data'][username_to_delete]

        save_users(st.session_state['users_data'])

        st.success(f"'{username_to_delete}' 사용자가 삭제되었습니다.")

        st.rerun()

    else:

        st.error("유효하지 않은 사용자이거나 삭제할 수 없습니다.")



def _handle_signup():

    username = st.session_state.auth_username

    password = st.session_state.auth_password

    height = st.session_state.auth_height

    weight = st.session_state.auth_weight

    conditions = st.session_state.auth_conditions

    age = st.session_state.auth_age



    if not (username and password and height is not None and weight is not None and age is not None):

        st.session_state.signup_message = ('error', '아이디, 비밀번호와 키, 몸무게, 나이를 모두 입력해야 합니다.')

        return



    ok, msg = signup(username, password, height, weight, conditions, age)

    if ok:

        st.session_state.signup_message = ('success', msg)

        st.session_state.auth_mode_radio = '로그인'

        st.session_state.auth_username_login = username

    else:

        st.session_state.signup_message = ('error', msg)



# -----------------------------

# Streamlit UI

# -----------------------------



st.set_page_config(page_title="헬스팝", layout="wide")



# 사이드바: 인증

with st.sidebar:

    st.title('헬스팝')

   

    if not st.session_state['logged_in']:

       

        mode = st.radio('모드 선택', ['로그인', '회원가입', '관리자 로그인'], key='auth_mode_radio')

       

        if mode == '회원가입':

            st.subheader("회원가입")

            username = st.text_input('아이디', key='auth_username')

            password = st.text_input('비밀번호', type='password', key='auth_password')

            st.markdown('---')

            st.markdown('**건강 정보 입력 (필수)**')

            age = st.number_input('나이', min_value=7, max_value=100, value=15, key='auth_age')

            col_h, col_w = st.columns(2)

            with col_h:

                height = st.number_input('키 (cm)', min_value=50, max_value=300, value=170, key='auth_height')

            with col_w:

                weight = st.number_input('몸무게 (kg)', min_value=10, max_value=500, value=70, key='auth_weight')

            conditions = st.text_area('병력/특이사항 (예: 고혈압, 당뇨, 임산부 등)', value='', key='auth_conditions')

            st.button('확인', on_click=_handle_signup)



            if 'signup_message' in st.session_state:

                status, msg = st.session_state.signup_message

                if status == 'success':

                    st.success(msg)

                    st.toast('회원가입 성공! 이제 로그인해주세요. 😄')

                else:

                    st.error(msg)

                del st.session_state.signup_message

       

        elif mode == '로그인':

            st.subheader("로그인")

            username = st.text_input('아이디', key='auth_username_login')

            password = st.text_input('비밀번호', type='password', key='auth_password_login')

           

            if st.button('확인'):

                ok, msg = login(username, password)

                if ok:

                    st.success(msg)

                    st.rerun()

                else:

                    st.error(msg)

                   

        elif mode == '관리자 로그인':

            st.subheader("관리자 로그인")

            admin_password = st.text_input('관리자 비밀번호', type='password', key='admin_password')

            if st.button('관리자 로그인'):

                ok, msg = admin_login(admin_password)

                if ok:

                    st.success(msg)

                    st.rerun()

                else:

                    st.error(msg)

   

    else:

        username = st.session_state['user']

        if username == 'admin':

            st.markdown(f"**👑 관리자 모드**")

        else:

            st.markdown(f"**로그인 중: {username}**")

            if st.button('사용자 정보 변경'):

                st.session_state['current_page'] = 'user_update'

                st.rerun()



        if st.button('로그아웃', on_click=logout):

            pass



        st.markdown('---')

       

        if username != 'admin':

            if 'confirm_delete' not in st.session_state:

                st.session_state['confirm_delete'] = False

           

            if not st.session_state['confirm_delete']:

                if st.button('회원 탈퇴', help='모든 데이터가 영구 삭제됩니다.', key='delete_account_btn'):

                    st.session_state['confirm_delete'] = True

                    st.rerun()

            else:

                st.warning('정말로 탈퇴하시겠습니까? 모든 데이터가 삭제됩니다.')

                col_del_yes, col_del_no = st.columns(2)

                with col_del_yes:

                    if st.button('네, 삭제하겠습니다.'):

                        delete_account(username)

                with col_del_no:

                    if st.button('취소', key='cancel_delete'):

                        st.session_state['confirm_delete'] = False

                        st.rerun()



if not st.session_state['logged_in']:

    st.subheader('앱을 사용하려면 로그인하세요. 🔒')

    st.stop()



# -----------------------------

# 🌟 관리자 페이지 (대규모 업데이트)

# -----------------------------

if st.session_state.get('user') == 'admin':

    st.title('관리자 페이지 ⚙️')

   

    admin_tabs = st.tabs(['대시보드', '사용자 관리', '공지사항 관리', '데이터 관리', '비밀번호 변경'])



    # --- 대시보드 탭 ---

    with admin_tabs[0]:

        st.header("서비스 현황 대시보드")

        all_users = {k: v for k, v in st.session_state['users_data'].items() if k != '_admin'}

        total_users = len(all_users)

        today_str = datetime.now().date().isoformat()

        new_users_today = sum(1 for u in all_users.values() if u.get('joined', '').startswith(today_str))

        active_plans = sum(1 for u in all_users.values() if u.get('plan'))

       

        col1, col2, col3 = st.columns(3)

        col1.metric("총 사용자 수", f"{total_users} 명")

        col2.metric("오늘 신규 가입", f"{new_users_today} 명")

        col3.metric("활성 식단 수", f"{active_plans} 개")

       

    # --- 사용자 관리 탭 ---

    with admin_tabs[1]:

        st.header("사용자 관리")

       

        if not all_users:

            st.info("아직 가입한 사용자가 없습니다.")

        else:

            user_list = sorted(all_users.keys())

           

            st.subheader("전체 사용자 목록")

            user_df_data = [{

                '아이디': name,

                '가입일': datetime.fromisoformat(data.get('joined')).strftime('%Y-%m-%d') if data.get('joined') else 'N/A',

                '식단 진행 여부': '✅' if data.get('plan') else '❌'

            } for name, data in all_users.items()]

            st.dataframe(pd.DataFrame(user_df_data), use_container_width=True)

           

            st.markdown("---")

           

            st.subheader("사용자 정보 상세 조회")

            selected_user_view = st.selectbox("정보를 조회할 사용자를 선택하세요.", user_list, key="view_user")

            if selected_user_view:

                user_details = all_users[selected_user_view]

                st.json(user_details, expanded=False)



            st.markdown("---")

           

            st.subheader("사용자 계정 삭제")

            st.warning("주의: 사용자 삭제는 되돌릴 수 없습니다.")

            selected_user_delete = st.selectbox("삭제할 사용자를 선택하세요.", user_list, key="delete_user")

            if st.button(f"'{selected_user_delete}' 사용자 삭제하기", type="primary"):

                admin_delete_user(selected_user_delete)



    # --- 공지사항 관리 탭 ---

    with admin_tabs[2]:

        st.header("공지사항 관리")

        current_announcement = load_announcement()

        if current_announcement:

            st.write("현재 공지:")

            st.info(f"{current_announcement['content']} ({current_announcement['timestamp']})")

       

        new_announcement = st.text_area("새로운 공지 내용을 입력하세요.", key="new_anno")

        if st.button("공지 게시"):

            if new_announcement:

                save_announcement(new_announcement)

                st.success("새로운 공지를 게시했습니다.")

                st.rerun()

            else:

                st.error("공지 내용을 입력해주세요.")



    # --- 데이터 관리 탭 ---

    with admin_tabs[3]:

        st.header("데이터 관리")

        st.subheader("사용자 데이터 백업")

        if st.button("users.json 파일 백업하기"):

            try:

                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                backup_filename = f"users_backup_{timestamp}.json"

                shutil.copy(USERS_DB, backup_filename)

                st.success(f"데이터 백업 완료! 파일명: {backup_filename}")

            except Exception as e:

                st.error(f"백업 실패: {e}")



    # --- 비밀번호 변경 탭 ---

    with admin_tabs[4]:

        st.header("관리자 비밀번호 변경")

        with st.form("admin_password_change_form"):

            new_password = st.text_input("새 비밀번호", type="password")

            confirm_password = st.text_input("새 비밀번호 확인", type="password")

            submitted = st.form_submit_button("비밀번호 변경")



            if submitted:

                if new_password and new_password == confirm_password:

                    st.session_state['users_data']['_admin']['password'] = new_password

                    save_users(st.session_state['users_data'])

                    st.success("관리자 비밀번호가 성공적으로 변경되었습니다.")

                elif not new_password:

                    st.error("새 비밀번호를 입력해주세요.")

                else:

                    st.error("비밀번호가 일치하지 않습니다.")

    st.stop()





# -----------------------------

# 로그인 성공 후 메인 앱 로직 (일반 사용자)

# -----------------------------

username = st.session_state['user']

user_data = st.session_state['users_data'].get(username, {})



st.title('헬스팝 (HealthPop) 🏋️‍♀️')



# 🌟 NEW: 공지사항 표시

announcement = load_announcement()

if announcement:

    st.info(f"📢 공지: {announcement['content']} ({announcement['timestamp']})")



today = datetime.now().date()

today_str = today.isoformat()



if 'diet' not in user_data:

    user_data['diet'] = {}

   

health_info = {

    'age': user_data.get('age', 20),

    'height': user_data.get('height', 170),

    'weight': user_data.get('weight', 70),

    'conditions': user_data.get('health_conditions', '없음')

}



# -----------------------------

# 🌟 사용자 정보 변경 페이지

# -----------------------------

if st.session_state.get('current_page') == 'user_update':

    st.header('사용자 정보 변경 📝')

   

    with st.form("user_update_form"):

        st.markdown("#### 건강 정보 수정")

       

        age_new = st.number_input('나이 (세)', min_value=7, max_value=100, value=health_info['age'], key='update_age')

       

        col_h_new, col_w_new = st.columns(2)

        with col_h_new:

            height_new = st.number_input('키 (cm)', min_value=50, max_value=300, value=health_info['height'], key='update_height')

        with col_w_new:

            weight_new = st.number_input('몸무게 (kg)', min_value=10, max_value=500, value=health_info['weight'], key='update_weight')

           

        conditions_new = st.text_area('병력/특이사항', value=health_info['conditions'], key='update_conditions')

       

        submitted = st.form_submit_button('정보 저장 및 복귀')

       

        if submitted:

            user_data['age'] = age_new

            user_data['height'] = height_new

            user_data['weight'] = weight_new

            user_data['health_conditions'] = conditions_new

            user_data['recommended_nutrients'] = calculate_and_save_recommendations(age_new)



            st.session_state['users_data'][username] = user_data

            save_users(st.session_state['users_data'])

           

            if user_data.get('plan'):

                st.warning("건강 정보가 변경되어 기존 식단 계획의 재검토가 필요합니다.")

           

            st.success("사용자 정보가 성공적으로 업데이트되었습니다.")

            st.session_state['current_page'] = 'main'

            st.rerun()

           

    st.stop()



# -----------------------------

# AI 식단 추천 및 목표 설정

# -----------------------------

if not user_data.get('plan'):

    st.subheader('AI 식단 추천 및 목표 설정 🎯')

    st.info(f"💡 현재 저장된 건강 정보: 키 {health_info['height']}cm, {health_info['weight']}kg, 특이사항: {health_info['conditions']}")

   

    recs = user_data.get('recommended_nutrients', {})

   

    st.markdown("### 1. 기본 설정")

   

    col_p, col_d, col_m = st.columns(3)

    with col_p:

        period = st.number_input('식단 기간(일)', min_value=1, max_value=30, value=7, key='common_period')

    with col_d:

        difficulty = st.selectbox('식단 난이도 선택', ['쉬움','보통','어려움'], key='common_difficulty')

    with col_m:

        meals_per_day = st.number_input('하루 끼니 수', min_value=1, max_value=10, value=3, step=1, key='meals_per_day')



    exclusions = st.text_input(

        '못 먹거나 알러지가 있는 음식 (예: 땅콩, 해산물)',

        value='', key='common_exclusions'

    )

   

    st.markdown("---")

   

    tab_goal, tab_free = st.tabs(["영양소 목표 기반 식단 만들기", "직접 식단 요청하기"])

   

    with tab_goal:

        with st.form("diet_plan_form_goal"):

            st.markdown("#### 영양소 목표 설정 (필수)")

            st.info("AI가 분석한 회원님의 권장 섭취량을 기본값으로 설정했습니다. 필요에 따라 조절할 수 있습니다.")

            col1, col2 = st.columns(2)

            with col1:

                protein_goal = st.number_input('단백질 목표(g)', min_value=0, max_value=500, value=int(recs.get('protein_g', 60)), key='goal_protein')

                fat_goal = st.number_input('지방 목표(g)', min_value=0, max_value=300, value=int(recs.get('fat_g', 50)), key='goal_fat')

                sodium_goal = st.number_input('나트륨 목표(mg)', min_value=0, max_value=5000, value=int(recs.get('sodium_mg_limit', 2000)), key='goal_sodium')

            with col2:

                carb_goal = st.number_input('탄수화물 목표(g)', min_value=0, max_value=800, value=int(recs.get('carbs_g', 300)), key='goal_carb')

                sugar_goal = st.number_input('당류 목표(g)', min_value=0, max_value=300, value=int(recs.get('sugar_g_limit', 50)), key='goal_sugar')

           

            st.markdown("---")

            st.markdown("#### 추가 요청 사항 (선택)")

            custom_request = st.text_area(

                '식단에 대한 특별 요청 (예: 일주일에 한 번은 치팅데이 메뉴 허용)',

                value='', key='goal_custom_request'

            )

           

            plan_submitted = st.form_submit_button('목표 기반 식단 시작 및 AI 계획 생성')



            if plan_submitted:

                goals = {

                    'protein_g': protein_goal,

                    'carb_g': carb_goal,

                    'fat_g': fat_goal,

                    'sugar_g': sugar_goal,

                    'sodium_mg': sodium_goal

                }

               

                with st.spinner(f"AI가 {period}일간의 맞춤 식단을 생성 중입니다..."):

                    plan_json_text = generate_diet_plan(period, meals_per_day, goals, difficulty, exclusions, health_info, custom_request, recs, mode="GOAL")

               

                if plan_json_text:

                    try:

                        cleaned_text = plan_json_text.split('```json\n')[-1].split('\n```')[0] if plan_json_text.strip().startswith('```') else plan_json_text

                        daily_plans = json.loads(cleaned_text)

                        final_plans = []

                        current_date = today

                        for day_plan in daily_plans:

                            day_plan['date'] = current_date.isoformat()

                            final_plans.append(day_plan)

                            current_date += timedelta(days=1)

                       

                        avg_nutrients = calculate_average_nutrients(final_plans)

                        plan = {

                            'mode': '목표 기반', 'period': period, 'meals_per_day': meals_per_day,

                            'goals': goals, 'difficulty': difficulty, 'exclusions': exclusions,

                            'custom_request': custom_request, 'start_date': today_str,

                            'daily_plans': final_plans

                        }

                        user_data['plan'] = plan

                        st.session_state['users_data'][username] = user_data

                        save_users(st.session_state['users_data'])

                        st.success(f'{period}일 목표 기반 식단이 시작되었습니다! 💪')

                        st.markdown("### 📝 AI 식단 일일 평균 분석 (참고)")

                        st.table(avg_nutrients)

                        st.rerun()

                    except json.JSONDecodeError:

                        st.error("AI가 유효한 식단 JSON 형식을 생성하지 못했습니다. AI 응답을 확인해주세요.")

                        st.code(plan_json_text)

                    except Exception as e:

                        st.error(f"식단 계획 저장 중 오류 발생: {e}")

                else:

                    st.error("AI 식단 생성에 실패했습니다. Gemini API 키를 확인하거나 다시 시도해주세요.")



    with tab_free:

        with st.form("diet_plan_form_free"):

            st.markdown("#### 특별 요청 사항 (필수)")

            custom_request = st.text_area(

                '**원하는 식단 내용을 구체적으로 입력하세요. (예: 일주일간 편의점 음식으로만, 주말은 일반식 허용)**',

                value='', key='free_custom_request'

            )

            st.warning("경고: 이 모드는 영양 목표를 무시하고 요청 사항에 집중합니다. 영양 밸런스가 맞지 않을 수 있습니다.")

            plan_submitted = st.form_submit_button('자유 요청 식단 시작 및 AI 계획 생성')

           

            if plan_submitted:

                if not custom_request:

                    st.error("자유 요청 기반 식단은 구체적인 요청 사항 입력이 필수입니다.")

                else:

                    goals = {}

                    with st.spinner(f"AI가 {period}일간의 특별 요청 식단을 생성 중입니다..."):

                        plan_json_text = generate_diet_plan(period, meals_per_day, goals, difficulty, exclusions, health_info, custom_request, recs, mode="FREE")

                   

                    if plan_json_text:

                        try:

                            cleaned_text = plan_json_text.split('```json\n')[-1].split('\n```')[0] if plan_json_text.strip().startswith('```') else plan_json_text

                            daily_plans = json.loads(cleaned_text)

                            final_plans = []

                            current_date = today

                            for day_plan in daily_plans:

                                day_plan['date'] = current_date.isoformat()

                                final_plans.append(day_plan)

                                current_date += timedelta(days=1)

                           

                            avg_nutrients = calculate_average_nutrients(final_plans)

                            plan = {

                                'mode': '자유 요청', 'period': period, 'meals_per_day': meals_per_day,

                                'goals': goals, 'difficulty': difficulty, 'exclusions': exclusions,

                                'custom_request': custom_request, 'start_date': today_str,

                                'daily_plans': final_plans

                            }

                            user_data['plan'] = plan

                            st.session_state['users_data'][username] = user_data

                            save_users(st.session_state['users_data'])

                            st.success(f'{period}일 자유 요청 기반 식단이 시작되었습니다! 🎉')

                            st.markdown("### 📝 AI 식단 일일 평균 분석 (참고)")

                            st.table(avg_nutrients)

                            st.rerun()

                        except json.JSONDecodeError:

                            st.error('AI가 유효한 식단 JSON 형식이 아닙니다. 원문 확인이 필요합니다.')

                            st.code(plan_json_text)

                        except Exception as e:

                            st.error(f"식단 계획 저장 중 오류 발생: {e}")

                    else:

                        st.error("AI 식단 생성에 실패했습니다. Gemini API 키를 확인하거나 다시 시도해주세요.")



# -----------------------------

# 식단 관리

# -----------------------------

else:

    st.subheader('식단 관리 메뉴')

    option = st.selectbox('선택하세요', ['오늘의 식단 계획', '현재진행현황 보기', 'AI 맞춤 영양소 분석', '식단 올리기', '식단 그만하기'], key='diet_option')

   

    if option == '오늘의 식단 계획':

        st.markdown(f'### 📅 오늘 ({today_str})의 AI 식단')

        today_plan = next((dp for dp in user_data['plan'].get('daily_plans', []) if dp.get('date') == today_str), None)

        if today_plan:

            st.success("AI가 제안한 오늘의 식단입니다.")

            st.write(f"**식단 모드:** {user_data['plan'].get('mode', '목표 기반')}")

            st.write(f"**총 끼니:** {user_data['plan'].get('meals_per_day', 3)}끼")

            if user_data['plan'].get('custom_request'):

                 st.info(f"**특별 요청:** {user_data['plan']['custom_request']}")

           

            meals_df = pd.DataFrame.from_dict(today_plan['meals'], orient='index', columns=['메뉴'])

            meals_df.index.name = '시간'

            st.table(meals_df)

            st.markdown("---")

            st.markdown("### 📝 오늘 목표 영양소")

            goals_data = user_data['plan'].get('goals', {})

            if not goals_data and user_data['plan'].get('mode') == '자유 요청':

                 st.write("자유 요청 기반 식단이므로, 엄격한 영양소 목표는 없습니다.")

            else:

                 st.table(pd.DataFrame([goals_data]))

        else:

            st.warning("오늘 날짜에 해당하는 AI 식단 계획이 없거나 식단 기간이 종료되었습니다.")

           

    elif option == '현재진행현황 보기':

        plan = user_data['plan']

        st.markdown('### 🏃‍♀️ 현재 식단 목표')

        st.write(f"**식단 모드:** {plan.get('mode', '목표 기반')}")

        st.write(f"**기간:** {plan.get('period')}일, 총 끼니: {plan.get('meals_per_day', 3)}끼, 시작일: {plan.get('start_date')}, 난이도: {plan.get('difficulty')}")

        if plan.get('exclusions'):

             st.info(f"**제외 음식:** {plan.get('exclusions')}")

        if plan.get('custom_request'):

             st.info(f"**특별 요청:** {plan.get('custom_request')}")

        st.markdown('**일일 목표 영양소:**')

        goals_data = plan.get('goals', {})

        if not goals_data and plan.get('mode') == '자유 요청':

             st.write("자유 요청 기반 식단입니다.")

        else:

             st.table(pd.DataFrame([goals_data]))

        st.markdown('### 📅 오늘 섭취 기록')

        today_diet = user_data.get('diet',{}).get(today_str,{})

        if today_diet.get('meals'):

            meals_data = today_diet['meals']

            meals_df = pd.DataFrame(meals_data)

            col_record, col_notes = st.columns([2, 1])

            with col_record:

                st.markdown("#### 섭취 기록 (식사별)")

                display_cols = [col for col in meals_df.columns if col != '추가 설명']

                st.dataframe(meals_df[display_cols].reset_index(drop=True))

            with col_notes:

                st.markdown("#### 📝 AI 추가 설명 요약")

                summary_df = meals_df[['음식명', '추가 설명']].rename(columns={'음식명': '식사', '추가 설명': '요약'})

                st.dataframe(summary_df.reset_index(drop=True), hide_index=True)

            st.markdown("---")

            total_nutrients = meals_df[['예상 칼로리(kcal)', '단백질(g)', '탄수화물(g)', '지방(g)', '당류(g)', '나트륨(mg)']].sum()

            st.markdown('**오늘 섭취 총합**')

            st.table(total_nutrients.to_frame().T)

           

            if plan.get('mode') == '목표 기반' and goals_data:

                st.markdown('#### 목표 대비 달성 현황')

                nutrients_mapping = {

                    '단백질(g)': ('protein_g', 'g'), '탄수화물(g)': ('carb_g', 'g'),

                    '지방(g)': ('fat_g', 'g'), '당류(g)': ('sugar_g', 'g'),

                    '나트륨(mg)': ('sodium_mg', 'mg'),

                }

                for consumed_key, (goal_key, unit) in nutrients_mapping.items():

                    if consumed_key in total_nutrients and goal_key in goals_data:

                        consumed = total_nutrients[consumed_key]

                        goal = goals_data[goal_key]

                        if goal > 0:

                            percent = (consumed / goal) * 100

                            if unit == 'mg' or consumed_key == '당류(g)':

                                status_emoji = "⚠️" if percent > 100 else "✅"

                            else:

                                status_emoji = "🔼" if percent > 100 else ("✅" if percent >= 80 else "🔽")

                            st.markdown(f"{status_emoji} **{consumed_key.split('(')[0]}** 목표({goal}{unit}) 대비 **{consumed:.1f}{unit}** 섭취 ({percent:.1f}%)")

                        else:

                            st.markdown(f"**{consumed_key.split('(')[0]}** 목표가 0{unit}이므로 달성률을 계산하지 않습니다.")

        else:

            st.info("오늘 기록된 식단이 없습니다.")

           

    elif option == 'AI 맞춤 영양소 분석':

        st.header(f"'{username}'님을 위한 AI 맞춤 영양소 분석 📊")

        if 'recommended_nutrients' in user_data:

            recs = user_data['recommended_nutrients']

            st.info(f"사용자의 나이({health_info['age']}세), 신체 정보를 바탕으로 AI가 분석한 일일 권장 섭취량입니다.")

            rec_data = {

                "영양소": ["칼로리 (kcal)", "탄수화물 (g)", "단백질 (g)", "지방 (g)", "당류 (g)", "나트륨 (mg)"],

                "권장 섭취량": [

                    f"{recs.get('calories_kcal', 0):.0f}", f"{recs.get('carbs_g', 0):.0f}",

                    f"{recs.get('protein_g', 0):.0f}", f"{recs.get('fat_g', 0):.0f}",

                    f"최대 {recs.get('sugar_g_limit', 0):.0f}", f"최대 {recs.get('sodium_mg_limit', 0):.0f}"

                ]

            }

            st.table(pd.DataFrame(rec_data))

        else:

            st.warning("사용자의 권장 영양소 정보를 불러올 수 없습니다. 정보를 다시 저장하려면 사용자 정보 변경을 시도해주세요.")



    elif option == '식단 올리기':

        yesterday = today - timedelta(days=1)

        ystr = yesterday.isoformat()

        if ystr in user_data['diet'] and user_data['diet'][ystr].get('notes'):

            st.markdown(f"**💡 어제 식단 피드백:** {user_data['diet'][ystr]['notes']}")

        with st.form("meal_upload_form"):

            uploaded_file = st.file_uploader('식사 사진 올리기', type=['jpg','jpeg','png'], key='meal_image_uploader')

            upload_submitted = st.form_submit_button('AI 분석 및 기록')

            if upload_submitted and uploaded_file:

                image = Image.open(uploaded_file)

                st.image(image, caption='업로드한 이미지', use_column_width=True)

                with st.spinner('AI가 음식 사진을 **더욱 정확하게** 분석 중입니다...'):

                    analysis_text = analyze_food_image(image)

                st.subheader('AI 분석 결과')

                try:

                    cleaned_text = analysis_text.split('```json\n')[-1].split('\n```')[0] if analysis_text.strip().startswith('```') else analysis_text

                    data = json.loads(cleaned_text)

                    for key in ["예상 칼로리(kcal)", "단백질(g)", "탄수화물(g)", "지방(g)", "당류(g)", "나트륨(mg)"]:

                        if key in data:

                            try:

                                data[key] = float(str(data[key]).replace(',', '').strip())

                            except (ValueError, TypeError):

                                data[key] = 0.0

                    st.table(pd.DataFrame([data]))

                    if today_str not in user_data['diet']:

                        user_data['diet'][today_str] = {'meals':[], 'notes': None}

                    user_data['diet'][today_str]['meals'].append(data)

                    st.session_state['users_data'][username] = user_data

                    save_users(st.session_state['users_data'])

                    st.success('식단 분석 및 기록이 완료되었습니다! 🍽️')

                except json.JSONDecodeError:

                    st.error('AI 결과가 유효한 JSON 형식이 아닙니다. 원문 확인이 필요합니다.')

                    st.code(analysis_text)

                except Exception as e:

                    st.error(f'데이터 처리 중 예상치 못한 오류 발생: {e}')



    elif option == '식단 그만하기':

        if st.button('식단 종료 확인'):

            user_data['plan'] = None

            st.session_state['users_data'][username] = user_data

            save_users(st.session_state['users_data'])

            st.success('식단이 종료되었습니다. 새로운 목표를 설정해주세요! 👋')

            st.rerun()



st.markdown('---')

st.caption('Powered by Gemini AI • HealthPop Prototype')

