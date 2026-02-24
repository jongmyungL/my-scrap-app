import io
import json
import os
import re
from configparser import ConfigParser
from datetime import datetime
from typing import Optional, Dict, Any, List, Union

import requests
import streamlit as st
from bs4 import BeautifulSoup
from dotenv import load_dotenv

# --- 크롤링용 User-Agent ---
CHROME_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

# --- 크롤링 라이브러리 준비 ---
try:
    from newspaper import Article, Config
    HAS_NEWSPAPER = True
except Exception:
    HAS_NEWSPAPER = False

try:
    import trafilatura
    from trafilatura.metadata import extract_metadata
    HAS_TRAFILATURA = True
except Exception:
    HAS_TRAFILATURA = False

# --- Gemini SDK (google-generativeai) ---
import google.generativeai as genai

# =========================
# 환경 변수 & Gemini Client
# =========================

load_dotenv()  # .env 로드

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if GEMINI_API_KEY:
    try:
        genai.configure(api_key=GEMINI_API_KEY)
    except Exception as e:
        print(f"[Gemini] 설정 실패: {e}")


def _get_available_flash_models() -> List[str]:
    """genai.list_models()로 가용 모델 중 generateContent 지원·이름에 flash 포함된 모델을 최신 순으로 반환. 없으면 빈 리스트."""
    try:
        candidates = []
        for model in genai.list_models():
            methods = getattr(model, "supported_generation_methods", None) or []
            if "generateContent" not in methods:
                continue
            name = getattr(model, "name", None) or ""
            if "flash" not in name.lower():
                continue
            # name 형식이 "models/gemini-1.5-flash" 등이면 그대로 사용
            candidates.append(name)
        # 최신 우선: 이름 내림차순 정렬 (2.x > 1.5 등)
        candidates.sort(reverse=True)
        return candidates
    except Exception:
        return []


# ==============
# 유틸리티 함수
# ==============

def escape_md_tilde(text: str) -> str:
    """마크다운에서 ~가 취소선으로 해석되지 않도록 이스케이프."""
    if not text:
        return ""
    return text.replace("~", "\\~")


def format_publish_date(date_value: Any) -> str:
    """datetime 또는 문자열을 사람 읽기 좋은 형식으로 변환."""
    if not date_value:
        return "날짜 정보 없음"

    if isinstance(date_value, datetime):
        return date_value.strftime("%Y-%m-%d %H:%M")

    # 그 외 타입(문자열 등)은 있는 그대로 반환
    return str(date_value)


# =====================
# 0) HTML 다운로드 및 줄바꿈 보존 전처리
# =====================

def fetch_html(url: str) -> Optional[str]:
    """requests로 HTML 다운로드. 실패 시 None."""
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": CHROME_USER_AGENT},
            timeout=15,
        )
        resp.raise_for_status()
        return resp.text or None
    except Exception:
        return None


def preprocess_html_for_paragraphs(html: str) -> str:
    """<br>을 \\n으로, <p>/<div> 끝에 \\n\\n을 넣어 문단 구분이 유지되도록 전처리한 HTML 반환."""
    if not html or not html.strip():
        return html
    try:
        from bs4 import NavigableString
        soup = BeautifulSoup(html, "html.parser")
        for br in soup.find_all("br"):
            br.replace_with(NavigableString("\n"))
        for tag in soup.find_all(["p", "div"]):
            tag.append(NavigableString("\n\n"))
        return str(soup)
    except Exception:
        return html


# =====================
# 0-2) 본문만 BeautifulSoup으로 재추출 (메뉴·광고 제외)
# =====================

def refine_body_with_bs(html: str) -> Optional[str]:
    """HTML에서 주요 본문 영역(<article>, 본문용 div 등)만 추출해 텍스트 반환. 실패 시 None."""
    if not html or not html.strip():
        return None
    try:
        soup = BeautifulSoup(html, "html.parser")
        candidates = []

        el = soup.find("article")
        if el:
            candidates.append(el.get_text(separator="\n\n", strip=True))

        for tag in soup.find_all("div", id=re.compile(r"article|content|body|post|main", re.I)):
            candidates.append(tag.get_text(separator="\n\n", strip=True))

        def class_matches(value):
            c = value or []
            s = " ".join(c) if isinstance(c, list) else str(c)
            return bool(re.search(r"article|content|body|post|news_body|article_body", s, re.I))

        for tag in soup.find_all("div", class_=class_matches):
            candidates.append(tag.get_text(separator="\n\n", strip=True))

        valid = [t for t in candidates if t and len(t) > 100]
        return max(valid, key=len) if valid else None
    except Exception:
        return None


# =====================
# 0-3) 부제(야마) 힌트 추출 (media_end_summary 등)
# =====================

def extract_subhead_hint(url: str) -> Optional[str]:
    """기사 URL HTML에서 부제 class media_end_summary를 찾아 텍스트 반환. 없으면 None."""
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": CHROME_USER_AGENT},
            timeout=15,
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        el = soup.find(class_="media_end_summary")
        if el is None:
            return None
        t = (el.get_text(strip=True) or "").strip()
        return t if len(t) > 0 else None
    except Exception:
        return None


# =====================
# 1) 기사 크롤링 함수들
# =====================

def extract_with_newspaper(url: str, html: str) -> Dict[str, Optional[str]]:
    """newspaper3k로 기사 정보 추출. article.text 사용 금지, 본문 HTML을 BeautifulSoup으로 get_text(separator='\\n\\n') 해서 문단 유지."""
    if not HAS_NEWSPAPER:
        raise RuntimeError("newspaper3k가 설치되어 있지 않습니다.")
    article = Article(url)
    article.download(input_html=html)
    article.parse()

    title = article.title or None
    publish_date = format_publish_date(article.publish_date) if article.publish_date else "날짜 정보 없음"
    top_image = article.top_image or None

    # article.text 사용 금지. 기사 본문 HTML을 가져와 BeautifulSoup으로 get_text(separator='\n\n')로 문단 유지
    body_html = getattr(article, "article_html", None) or getattr(article, "html", "") or ""
    if not body_html and getattr(article, "top_node", None) is not None:
        try:
            from lxml import etree
            body_html = etree.tostring(
                article.top_node, encoding="unicode", method="html"
            )
        except Exception:
            pass
    if body_html:
        soup = BeautifulSoup(body_html, "html.parser")
        text = soup.get_text(separator="\n\n", strip=True)
    else:
        text = ""
    text = (text or "").strip()

    return {
        "title": title,
        "publish_date": publish_date,
        "top_image": top_image,
        "text": text,
    }


def extract_with_trafilatura(html: str, url: str) -> Dict[str, Optional[str]]:
    """trafilatura로 기사 정보 추출. 전처리된 HTML 문자열 사용 (직접 다운로드 안 함)."""
    if not HAS_TRAFILATURA:
        raise RuntimeError("trafilatura가 설치되어 있지 않습니다.")
    if not html or not html.strip():
        raise RuntimeError("HTML이 비어 있습니다.")
    text = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=False,
        favor_recall=True,
    )
    meta = extract_metadata(html, url=url)
    title = meta.title if meta and meta.title else None
    publish_date = format_publish_date(meta.date) if meta and meta.date else "날짜 정보 없음"
    top_image = None
    return {
        "title": title,
        "publish_date": publish_date,
        "top_image": top_image,
        "text": (text or "").strip(),
    }


def extract_article(url: str, html: str) -> Dict[str, Optional[str]]:
    """전처리된 HTML로 기사 추출: newspaper3k 우선, 실패 시 trafilatura."""
    last_error = None
    if HAS_NEWSPAPER:
        try:
            data = extract_with_newspaper(url, html)
            if data.get("text") and len(data["text"]) > 300:
                return data
            last_error = RuntimeError("newspaper3k 본문이 너무 짧습니다.")
        except Exception as e:
            last_error = e
    if HAS_TRAFILATURA:
        try:
            data = extract_with_trafilatura(html, url)
            if data.get("text"):
                return data
            last_error = RuntimeError("trafilatura로도 본문을 추출하지 못했습니다.")
        except Exception as e:
            last_error = e
    raise RuntimeError(f"기사 크롤링에 실패했습니다: {last_error}")


# =======================
# 2) Gemini 메타데이터·본문 추출 (JSON)
# =======================

def _is_quota_error(e: Exception) -> bool:
    """429 Quota Exceeded 등 할당량 초과 에러인지 판별."""
    msg = (str(e) or "").lower()
    return (
        "429" in msg
        or "quota" in msg
        or "resource exhausted" in msg
        or "resource_exhausted" in msg
    )


def extract_article_metadata_with_gemini(
    raw_text: str,
    subhead_hint: Optional[str] = None,
) -> Dict[str, Any]:
    """Gemini로 제목·부제목·기자명·이메일·순수 본문을 JSON으로 추출. 429 시 다음 모델로 자동 재시도."""
    if not raw_text.strip():
        raise ValueError("정제할 본문 텍스트가 없습니다.")

    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY가 .env 또는 환경변수에 설정되어 있지 않습니다."
        )

    max_chars = 15000
    truncated_text = raw_text[:max_chars]

    hint_block = ""
    if subhead_hint and subhead_hint.strip():
        hint_block = f"""
[부제 힌트] (파이썬으로 추출한 부제/야마. 이 값이 있으면 sub_headline에 이 내용을 사용해 줘)
{subhead_hint.strip()}
"""
    else:
        hint_block = """
[부제 힌트] (비어 있음)
"""
    anti_hallucination = """
- [부제 엄격 규칙] 내가 파이썬 코드로 추출해서 넘겨준 [부제 힌트] 데이터가 비어있다면, 이 기사에는 원래 부제가 없는 것이다. 따라서 절대로 본문의 첫 문장을 떼어오거나, 기사 내용을 스스로 요약해서 부제를 지어내지 마라. 부제 힌트가 없을 경우 sub_headline 필드는 무조건 null로 응답해라.
"""

    prompt = f"""
너는 전문 뉴스 편집자야. 전달된 텍스트에서 1) 제목, 2) 부제목(없으면 null), 3) 기자 이름, 4) 기자 이메일, 5) 순수 기사 본문만 추출해. 본문에서 광고, 후원 문구, 언론사 공지, 관련기사 목록, SNS 공유 문구는 무조건 삭제해.
{hint_block}
[원문 시작]
{truncated_text}
[원문 끝]

응답은 반드시 다음 JSON 형식만 따라라. 다른 설명 없이 JSON만 출력해라.
{{"title": "기사 제목", "sub_headline": "부제(없으면 null)", "reporter_name": "기자이름 또는 null", "reporter_email": "이메일 또는 null", "clean_body": ["첫 번째 문단", "두 번째 문단", "세 번째 문단", ...]}}

규칙:
- title: 전달된 텍스트에서 추출한 기사 제목. 없으면 null.
- sub_headline: 부제(야마). 없으면 null. 부제 힌트가 비어 있으면 절대 만들어 내지 마라.
- reporter_name, reporter_email: 기자 정보. 없으면 null.
- clean_body: 순수 기사 본문만 문단 단위로 문자열 배열(List[str]). 광고·후원·공지·관련기사·SNS 문구는 넣지 마라. 문단은 \\n\\n 기준으로 분리해 배열에 순서대로 넣어라.
{anti_hallucination}
"""

    model_candidates = _get_available_flash_models()
    if not model_candidates:
        raise RuntimeError(
            "사용 가능한 AI 모델을 찾을 수 없습니다. "
            "API 키와 인터넷 연결을 확인해 주세요."
        )

    last_error: Optional[Exception] = None
    for model_name in model_candidates:
        try:
            model = genai.GenerativeModel(model_name)
            try:
                from google.generativeai.types import GenerationConfig
                config = GenerationConfig(response_mime_type="application/json")
                response = model.generate_content(prompt, generation_config=config)
            except Exception:
                response = model.generate_content(prompt)

            raw_response = (response.text if response and response.text else "").strip()
            if not raw_response:
                continue

            json_str = raw_response
            code_block = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", json_str)
            if code_block:
                json_str = code_block.group(1).strip()
            data = json.loads(json_str)

            for key in ("title", "sub_headline", "reporter_name", "reporter_email", "clean_body"):
                if key not in data:
                    data[key] = None

            raw_body = data.get("clean_body")
            if isinstance(raw_body, list):
                data["clean_body"] = [str(p).strip() for p in raw_body if str(p).strip()]
            elif isinstance(raw_body, str) and raw_body.strip():
                data["clean_body"] = [p.strip() for p in raw_body.split("\n") if p.strip()]
            else:
                data["clean_body"] = []
            if not data["clean_body"]:
                continue

            print(f"가용 모델 확인: {model_name}")
            return data
        except Exception as e:
            if _is_quota_error(e):
                last_error = e
                print(f"[Gemini] {model_name} 할당량 초과, 다음 모델 시도.")
                continue
            raise

    raise RuntimeError(
        "오늘의 모든 AI 모델 사용량을 소진했습니다. "
        "내일 다시 시도하거나 다른 API 키를 사용해 주세요."
    )


# =======================
# 3) 워드 문서 생성
# =======================

def _safe_docx_filename(title: str) -> str:
    """기사 제목을 .docx 파일명으로 쓸 수 있게 정리 (특수문자 제거 등)."""
    if not title or not title.strip():
        return "기사.docx"
    s = re.sub(r'[<>:"/\\|?*]', "", title)
    s = re.sub(r"\s+", " ", s).strip()
    s = (s[:80] + "…") if len(s) > 80 else s
    return (s or "기사") + ".docx"


def create_word_doc(
    title: str,
    sub_headline: Optional[str],
    publish_date: str,
    reporter_name: Optional[str],
    reporter_email: Optional[str],
    clean_body: Union[List[str], str],
) -> bytes:
    """메모리에서 .docx 문서를 생성해 바이트로 반환. clean_body는 문단 리스트(List[str])."""
    from docx import Document
    from docx.oxml.ns import qn

    doc = Document()

    # 한글 깨짐 방지: 기본 스타일에 맑은 고딕 적용
    from docx.oxml import OxmlElement
    for style_name in ("Normal", "Heading 1", "Heading 2"):
        if style_name not in doc.styles:
            continue
        style = doc.styles[style_name]
        style.font.name = "맑은 고딕"
        try:
            rPr = getattr(style._element, "rPr", None)
            if rPr is None:
                rPr = OxmlElement("w:rPr")
                style._element.append(rPr)
            rFonts = getattr(rPr, "rFonts", None)
            if rFonts is None:
                rFonts = OxmlElement("w:rFonts")
                rPr.append(rFonts)
            rFonts.set(qn("w:eastAsia"), "맑은 고딕")
        except Exception:
            pass

    doc.add_heading(title, level=1)

    if sub_headline:
        p = doc.add_paragraph()
        run = p.add_run(sub_headline)
        run.italic = True

    meta_parts = [publish_date]
    if reporter_name:
        meta_parts.append(f"기자: {reporter_name}")
    if reporter_email:
        meta_parts.append(f"이메일: {reporter_email}")
    doc.add_paragraph("  ·  ".join(meta_parts))
    doc.add_paragraph()

    # clean_body: 리스트인지 확인 후, 빈 줄이 아닌 경우에만 각각 add_paragraph
    paragraphs = (
        clean_body
        if isinstance(clean_body, list)
        else [p.strip() for p in str(clean_body).split("\n") if p.strip()]
    )
    for paragraph in paragraphs:
        p = (paragraph if isinstance(paragraph, str) else str(paragraph)).strip()
        if p:
            doc.add_paragraph(p)

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()


# ==============
# 4) Streamlit UI
# ==============

def main():
    st.set_page_config(page_title="통합 뉴스 스크래퍼", layout="wide")
    st.title("통합 뉴스 스크래퍼")

    st.write(
        "국내·외 대부분의 뉴스 사이트 URL을 입력하면, "
        "기사 본문을 크롤링한 뒤 Gemini가 불필요한 요소를 제거해서 "
        "깨끗한 기사 텍스트만 보여줍니다."
    )

    url = st.text_input("뉴스 기사 URL을 입력하세요.", placeholder="예: https://news.naver.com/...")
    run_button = st.button("스크랩 실행")

    if run_button:
        if not url.strip():
            st.warning("먼저 뉴스 기사 URL을 입력해 주세요.")
            return

        if not GEMINI_API_KEY:
            st.error(
                "`.env` 파일에 GEMINI_API_KEY를 설정해 주세요."
            )
            return

        # -------------------
        # 1단계: HTML 다운로드 → 줄바꿈 보존 전처리 → 기사 추출
        # -------------------
        with st.spinner("기사 페이지를 불러오는 중입니다..."):
            html = fetch_html(url)
        if not html:
            st.warning("페이지를 가져오지 못했습니다. URL과 네트워크를 확인해 주세요.")
            return

        html = preprocess_html_for_paragraphs(html)

        with st.spinner("기사 내용을 추출하는 중입니다..."):
            try:
                article = extract_article(url, html)
            except Exception:
                st.warning(
                    "이 기사는 보안이 강력하거나 본문 텍스트가 없는 구조라 추출할 수 없습니다."
                )
                return

        st.success("기사 크롤링 완료!")

        title = article.get("title") or "제목 정보 없음"
        publish_date = article.get("publish_date") or "날짜 정보 없음"
        top_image = article.get("top_image")
        raw_text = article.get("text") or ""

        # 본문이 지저분할 수 있으면 BeautifulSoup으로 본문 영역만 재추출
        refined = refine_body_with_bs(html)
        if refined and len(refined) > len(raw_text):
            raw_text = refined

        # 부제(야마) 힌트
        extracted_summary: Optional[str] = None
        try:
            extracted_summary = extract_subhead_hint(url)
        except Exception:
            pass

        # ----------------------
        # 2단계: Gemini로 부제목·기자·본문 추출 (JSON, clean_body는 문단 배열)
        # ----------------------
        if not raw_text:
            st.warning("본문 텍스트를 가져오지 못해 AI 추출을 수행할 수 없습니다.")
            return

        with st.spinner("AI가 부제목·기자 정보·본문을 추출하는 중입니다..."):
            try:
                gemini_data = extract_article_metadata_with_gemini(
                    raw_text,
                    subhead_hint=extracted_summary,
                )
            except Exception as e:
                st.error(f"AI 추출 중 오류가 발생했습니다: {e}")
                return

        # Gemini에서 제목이 오면 우선 사용
        display_title = (gemini_data.get("title") or "").strip() or title
        sub_headline = gemini_data.get("sub_headline")
        reporter_name = gemini_data.get("reporter_name")
        reporter_email = gemini_data.get("reporter_email")
        clean_body = gemini_data.get("clean_body") or []  # List[str]

        # ---------- UI: 상단 = 제목, 부제목(이탤릭), 기자 정보 ----------
        st.markdown(f"## {escape_md_tilde(display_title)}")
        if sub_headline:
            st.caption(f"*{escape_md_tilde(sub_headline)}*")
        # 기자 정보 (날짜 + 기자명 + 이메일)
        reporter_parts = [f"📅 {publish_date}"]
        if reporter_name:
            reporter_parts.append(f"**기자:** {escape_md_tilde(reporter_name)}")
        if reporter_email:
            reporter_parts.append(f"**이메일:** {escape_md_tilde(reporter_email)}")
        st.caption("  ·  ".join(reporter_parts))
        st.markdown("---")

        # ---------- 중앙: 본문 (문단별 st.write) ----------
        body_list = clean_body if isinstance(clean_body, list) else []
        for paragraph in body_list:
            p = (paragraph if isinstance(paragraph, str) else str(paragraph)).strip()
            if p:
                st.write(escape_md_tilde(p))
                st.write("")
        st.markdown("---")

        # 대표 보도사진: 맨 아래(다운로드 버튼 바로 위)에 배치
        if top_image:
            try:
                st.image(top_image, use_column_width=True)
            except Exception:
                pass

        # ---------- 하단: 대표 보도사진 하나 (위에서 이미 출력) → 워드 다운로드 버튼 ----------
        docx_bytes = create_word_doc(
            title=display_title,
            sub_headline=sub_headline,
            publish_date=publish_date,
            reporter_name=reporter_name,
            reporter_email=reporter_email,
            clean_body=clean_body,
        )
        st.download_button(
            label="📥 워드 파일로 다운로드",
            data=docx_bytes,
            file_name=_safe_docx_filename(display_title),
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )


if __name__ == "__main__":
    main()