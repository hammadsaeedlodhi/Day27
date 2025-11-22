# app.py
import streamlit as st
import os
import re
import json
import time
from typing import List, Dict, Any, Optional
from yt_dlp import YoutubeDL
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from tqdm import tqdm
import openai
from pathlib import Path
from dotenv import load_dotenv
import nltk
from nltk.corpus import wordnet as wn

# ensure nltk wordnet data (used for local query expansion fallback)
try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet")

# -------------------------
# Utility functions
# -------------------------
def ensure_folder(folder: str):
    Path(folder).mkdir(parents=True, exist_ok=True)

def save_text(path: str, content: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def extract_video_id(url_or_id: str) -> str:
    """Return a YouTube video id from a URL or id string."""
    # typical patterns
    if re.match(r'^[A-Za-z0-9_-]{10,}$', url_or_id):
        return url_or_id
    m = re.search(r'(?:v=|/watch\?v=|youtu\.be/)([A-Za-z0-9_-]{10,})', url_or_id)
    if m:
        return m.group(1)
    # fallback take last part
    return url_or_id.split("/")[-1]

# -------------------------
# YouTube channel scanning
# -------------------------
YDL_OPTS = {
    "quiet": True,
    "no_warnings": True,
    "skip_download": True,
    "extract_flat": True,  # faster
    "skip_download": True
}

def list_videos_from_channel(channel_videos_url: str, max_videos: int = 50, fallback_scan: bool = True) -> List[Dict[str, Any]]:
    """
    Uses yt_dlp to list videos from the provided channel /videos URL.
    If fallback_scan=True, this will try a more thorough yt_dlp extraction.
    Returns a list of dicts with minimal metadata: id, title, url, description (maybe).
    """
    videos = []
    ydl_opts = YDL_OPTS.copy()
    ydl_opts["extract_flat"] = True
    with YoutubeDL(ydl_opts) as ydl:
        try:
            info = ydl.extract_info(channel_videos_url, download=False)
        except Exception as e:
            st.warning(f"yt-dlp quick extract failed: {e}")
            info = None

    # info might include entries
    if info and "entries" in info:
        entries = info["entries"]
        for entry in entries[:max_videos]:
            vid = {}
            vid_id = entry.get("id") or extract_video_id(entry.get("url", ""))
            vid["id"] = vid_id
            vid["title"] = entry.get("title", "")
            vid["url"] = f"https://youtu.be/{vid_id}"
            vid["description"] = entry.get("description", "") or ""
            videos.append(vid)

    # fallback: try a more in-depth playlist extraction (channel's upload playlist)
    if fallback_scan and len(videos) < max_videos:
        try:
            # attempt to extract the channel page as a playlist of uploads
            ydl_opts2 = YDL_OPTS.copy()
            ydl_opts2["extract_flat"] = False  # more detailed
            with YoutubeDL(ydl_opts2) as ydl:
                info2 = ydl.extract_info(channel_videos_url, download=False)
            if info2 and "entries" in info2:
                for entry in info2["entries"][:max_videos]:
                    vid_id = entry.get("id") or extract_video_id(entry.get("webpage_url", ""))
                    videos.append({
                        "id": vid_id,
                        "title": entry.get("title", ""),
                        "url": entry.get("webpage_url", f"https://youtu.be/{vid_id}"),
                        "description": entry.get("description", "") or ""
                    })
        except Exception as e:
            st.info(f"fallback yt-dlp scan failed or returned limited results: {e}")

    # dedupe by id and limit
    unique = {}
    for v in videos:
        unique[v["id"]] = v
    out = list(unique.values())[:max_videos]
    return out

# -------------------------
# Transcript fetching
# -------------------------
def fetch_transcript_snippets(video_id: str, window: int = 5, max_chars: int = 500) -> List[Dict[str, Any]]:
    """
    Returns a list of transcript snippets as dicts: {text, start, duration}
    If transcripts disabled or not found, returns empty list.
    """
    try:
        transcript = YouTubeTranscriptApi.get_transcript(video_id)
    except TranscriptsDisabled:
        return []
    except Exception:
        return []

    snippets = []
    # combine contiguous small lines into snippet chunks
    current_text = []
    current_start = None
    current_duration = 0.0
    for seg in transcript:
        t_text = seg.get("text", "").strip()
        if not t_text:
            continue
        if current_start is None:
            current_start = seg["start"]
        current_text.append(t_text)
        current_duration += seg.get("duration", 0.0)
        # join into chunk when we exceed chars threshold
        if sum(len(s) for s in current_text) >= max_chars:
            snippets.append({
                "text": " ".join(current_text),
                "start": current_start,
                "duration": current_duration
            })
            current_text = []
            current_start = None
            current_duration = 0.0
    if current_text:
        snippets.append({
            "text": " ".join(current_text),
            "start": current_start,
            "duration": current_duration
        })
    return snippets

# -------------------------
# Query expansion
# -------------------------
def expand_query_local(query: str, max_synonyms: int = 6) -> List[str]:
    """Use WordNet to expand a query to synonyms / related lemmas (simple)."""
    words = query.split()
    expansions = {query}
    for w in words:
        for syn in wn.synsets(w):
            for lemma in syn.lemmas()[:max_synonyms]:
                candidate = lemma.name().replace("_", " ")
                if candidate and candidate.lower() != w.lower():
                    expansions.add(candidate)
    # return as list sorted
    return list(expansions)

def expand_query_openai(api_key: str, query: str, n: int = 6) -> List[str]:
    """Ask OpenAI to expand query into related search terms (if user supplies API key)."""
    openai.api_key = api_key
    prompt = f"Provide {n} short alternative search phrases (comma-separated) that broaden the meaning of this query for searching YouTube videos:\n\nQuery: {query}\n\nOutput only a comma separated list."
    try:
        resp = openai.ChatCompletion.create(
            model="gpt-4o-mini",  # flexible — user can change
            messages=[{"role":"user","content":prompt}],
            max_tokens=150,
            temperature=0.6,
        )
        text = resp["choices"][0]["message"]["content"]
        parts = re.split(r'[,;\n]+', text)
        parts = [p.strip() for p in parts if p.strip()]
        # ensure original query present
        if query not in parts:
            parts.insert(0, query)
        return parts[:n+1]
    except Exception:
        # fallback to local expansion
        return expand_query_local(query)

# -------------------------
# Search function
# -------------------------
def search_channel(videos: List[Dict[str,Any]], query: str, api_key: Optional[str] = None, expand: bool = True) -> List[Dict[str,Any]]:
    """
    Returns ranked matches (video metadata + matched snippet if transcript available).
    Simple matching: title, description, and transcript snippet contains any expansion term.
    """
    expansions = [query]
    if expand:
        if api_key:
            try:
                expansions = expand_query_openai(api_key, query, n=6)
            except Exception:
                expansions = expand_query_local(query)
        else:
            expansions = expand_query_local(query)

    matches = []
    for v in videos:
        score = 0
        matched_snippets = []
        combined_text = (v.get("title","") + " " + v.get("description","")).lower()
        for term in expansions:
            t = term.lower()
            if t in combined_text:
                score += 3
        # transcripts: try to fetch 1 snippet (cheaper)
        try:
            snippets = fetch_transcript_snippets(v["id"], max_chars=300)
        except Exception:
            snippets = []
        for s in snippets:
            s_text = s["text"].lower()
            for term in expansions:
                if term.lower() in s_text:
                    score += 2
                    matched_snippets.append({"snippet": s["text"], "start": s["start"], "duration": s["duration"]})
        if score > 0:
            matches.append({
                "video": v,
                "score": score,
                "matched_snippets": matched_snippets
            })
    # sort
    matches.sort(key=lambda x: x["score"], reverse=True)
    return matches

# -------------------------
# CrewAI Agent classes (Researcher & Writer)
# -------------------------
class ResearcherAgent:
    """
    A simple 'Researcher' agent that collects top matches and synthesizes a research brief.
    Uses OpenAI ChatCompletion — user must provide API key.
    """
    def __init__(self, openai_api_key: str, model: str = "gpt-4o-mini"):
        self.api_key = openai_api_key
        self.model = model
        openai.api_key = openai_api_key

    def synthesize_brief(self, query: str, matches: List[Dict[str,Any]], channel_url: str, max_videos:int=5) -> str:
        """
        Build a structured research brief in Markdown summarizing:
        - research question
        - top videos list + short notes + key timestamps
        - suggested outline for blog
        """
        top = matches[:max_videos]
        # build prompt payload
        video_sections = []
        for m in top:
            v = m["video"]
            snippets = m.get("matched_snippets", [])[:3]
            snippet_texts = "\n".join([f"- ({s['start']}s) {s['snippet'][:300]}..." for s in snippets]) if snippets else "- No transcript snippets available"
            video_sections.append(f"### {v.get('title')}\nURL: {v.get('url')}\n\nDescription excerpt:\n```\n{(v.get('description','')[:800]).strip()}\n```\n\nTranscript hints:\n{snippet_texts}\n")

        prompt = f"""
You are a research assistant. Produce a structured research brief (Markdown) for this research query and channel.

Research query: "{query}"
Channel videos listing page: {channel_url}

Include:
1) A concise research summary (3-4 sentences).
2) Top {len(top)} relevant videos with title, url, short 2-3 sentence note about why it's relevant, and key transcript snippets/timestamps.
3) 5 short bullet takeaways the writer should incorporate.
4) A suggested 6-section blog outline with headings and 1-sentence note for each section.
5) A list of suggested keywords/SEO phrases.

Videos to include (raw data for your reference):
{chr(10).join(video_sections)}

Return the whole thing as Markdown.
"""
        # call OpenAI
        try:
            resp = openai.ChatCompletion.create(
                model=self.model,
                messages=[{"role":"system","content":"You are an expert researcher and technical writer."},
                          {"role":"user","content":prompt}],
                temperature=0.4,
                max_tokens=1200,
            )
            content = resp["choices"][0]["message"]["content"]
        except Exception as e:
            # fallback: create a minimal brief using available data
            content = "# Research Brief\n\n**Note:** OpenAI call failed: " + str(e) + "\n\n"
            content += f"Query: {query}\n\nTop videos:\n"
            for m in top:
                v = m["video"]
                content += f"- {v['title']} — {v['url']}\n"
                for s in m.get("matched_snippets", [])[:2]:
                    content += f"  - snippet ({s['start']}s): {s['snippet'][:200]}...\n"
            content += "\n*Use an API key to generate a richer brief.*"
        return content

class WriterAgent:
    """
    A simple 'Writer' agent that takes the research brief and crafts a blog post in Markdown.
    Uses OpenAI ChatCompletion; user must provide API key.
    """
    def __init__(self, openai_api_key: str, model: str = "gpt-4o-mini"):
        self.api_key = openai_api_key
        self.model = model
        openai.api_key = openai_api_key

    def write_blog_post(self, brief_markdown: str, tone: str = "informative, friendly", word_target: int = 700) -> str:
        """
        Create a blog post in Markdown using the given research brief.
        """
        prompt = f"""
You are a professional blog writer. Use the research brief below to write a blog post in Markdown.
Desired tone: {tone}
Approximate word count: {word_target}

Research brief:
-----
{brief_markdown}
-----

Produce:
- A title
- A short meta description (one sentence)
- The blog body with headings and subheadings following the suggested outline in the brief.
- Use timestamps and quotes from the videos when relevant.
- Include a 3-item conclusion and 3 suggested tweet-length promotional lines.
Return only Markdown output.
"""
        try:
            resp = openai.ChatCompletion.create(
                model=self.model,
                messages=[{"role":"system","content":"You are a creative technical writer."},
                          {"role":"user","content":prompt}],
                temperature=0.6,
                max_tokens=1400,
            )
            content = resp["choices"][0]["message"]["content"]
        except Exception as e:
            # fallback minimal post
            content = "# Blog Post\n\n**Note:** OpenAI call failed: " + str(e) + "\n\nUse an API key for full output.\n\n"
            content += brief_markdown[:2000]
        return content

# -------------------------
# Streamlit UI / Main
# -------------------------
st.set_page_config(page_title="CrewAI YouTube → Blog Generator", layout="wide")
st.title("CrewAI — YouTube Channel → Blog Generator by HammadLodhi")

# Sidebar inputs
st.sidebar.header("Inputs")
channel_videos_url = st.sidebar.text_input("YouTube channel /videos URL", value="https://www.youtube.com/c/CHANNEL_NAME/videos")
query = st.sidebar.text_input("Research query (short)", value="how to fine-tune GPT models")
max_videos = st.sidebar.slider("Max videos to scan", min_value=5, max_value=100, value=25, step=5)
use_fallback = st.sidebar.checkbox("Enable yt-dlp fallback deep scan", value=True)
use_query_expansion = st.sidebar.checkbox("Use query expansion (OpenAI or local)", value=True)
n_top_results = st.sidebar.slider("Top matches to include in research brief",  min_value=1, max_value=10, value=5)
openai_api_key = st.sidebar.text_input("OpenAI API Key (optional, improves expansion & generation)", type="password")
tone = st.sidebar.selectbox("Blog tone", ["informative, friendly", "professional", "casual", "technical"])
word_target = st.sidebar.number_input("Target words for blog", min_value=300, max_value=3000, value=800, step=100)

st.sidebar.markdown("---")
st.sidebar.markdown("Outputs will be saved to `research-brief.md` and `blog-post.md` in the working directory.")
st.sidebar.markdown("Run: `streamlit run app.py`")

# main actions
run_button = st.button("Run CrewAI pipeline")

if run_button:
    if not channel_videos_url or not query:
        st.error("Provide channel URL and a query.")
    else:
        with st.spinner("Scanning channel and collecting data..."):
            videos = list_videos_from_channel(channel_videos_url, max_videos=max_videos, fallback_scan=use_fallback)
            st.success(f"Found {len(videos)} videos (scanned up to {max_videos}).")
            st.info("Running search over video titles/descriptions/transcripts (this may fetch transcripts).")
            matches = search_channel(videos, query, api_key=openai_api_key if use_query_expansion else None, expand=use_query_expansion)
            st.write(f"Found {len(matches)} matching videos for query '{query}'.")
        # Prepare a raw results tab
        ensure_folder("outputs")
        raw_results_path = os.path.join("outputs", "raw-results.json")
        with open(raw_results_path, "w", encoding="utf-8") as f:
            json.dump({"videos": videos, "matches": matches}, f, indent=2, ensure_ascii=False)

        # Run Researcher (task 1)
        researcher = None
        if openai_api_key:
            researcher = ResearcherAgent(openai_api_key)
        else:
            # create a dummy agent that will produce a simple brief
            researcher = ResearcherAgent(openai_api_key="")  # will fallback on failure

        with st.spinner("Researcher: synthesizing research brief..."):
            brief_md = researcher.synthesize_brief(query, matches, channel_videos_url, max_videos=n_top_results)
            save_text(os.path.join("outputs", "research-brief.md"), brief_md)
            st.success("Research brief saved to outputs/research-brief.md")

        # Run Writer (task 2) sequentially
        writer = WriterAgent(openai_api_key) if openai_api_key else WriterAgent(openai_api_key="")
        with st.spinner("Writer: creating blog post from brief..."):
            blog_md = writer.write_blog_post(brief_md, tone=tone, word_target=word_target)
            save_text(os.path.join("outputs", "blog-post.md"), blog_md)
            st.success("Blog post saved to outputs/blog-post.md")

        # show tabs
        tab1, tab2, tab3 = st.tabs(["Research Brief", "Blog Post", "Raw Results (JSON)"])
        with tab1:
            st.markdown("### Research Brief")
            st.markdown(brief_md, unsafe_allow_html=True)
            st.download_button("Download research-brief.md", data=brief_md, file_name="research-brief.md", mime="text/markdown")
        with tab2:
            st.markdown("### Blog Post (Markdown)")
            st.markdown(blog_md, unsafe_allow_html=True)
            st.download_button("Download blog-post.md", data=blog_md, file_name="blog-post.md", mime="text/markdown")
        with tab3:
            st.download_button("Download raw-results.json", data=open(raw_results_path,"r",encoding="utf-8").read(), file_name="raw-results.json", mime="application/json")
            st.code(open(raw_results_path,"r",encoding="utf-8").read(), language="json")

        st.balloons()
        st.success("Pipeline complete. Files saved in ./outputs/")

# Helpful quick instructions
st.markdown("---")
st.markdown("### Notes / Tips")
st.markdown("""
- Provide your **OpenAI API key** for best results (query expansion + agent outputs).
- `yt-dlp` fallback scan is slower but catches newly published videos and richer metadata.
- Transcript fetching uses `youtube-transcript-api` and will silently skip videos without transcripts.
- The agents in this sample use OpenAI ChatCompletion — change `model` strings in the code if needed.
""")
