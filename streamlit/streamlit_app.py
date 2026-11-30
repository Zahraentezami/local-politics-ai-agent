"""Streamlit presentation layer for the Local Politics Search Agent."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
PROJECT_ROOT=ROOT.parent
SOURCE_DIR=PROJECT_ROOT / "src"
if not (SOURCE_DIR / "search_runtime.py").is_file():
    SOURCE_DIR=ROOT
sys.path.insert(0,str(SOURCE_DIR))
from search_runtime import Runtime, resolve, search, visible_sources

def app():
    import streamlit as st
    st.set_page_config(page_title='Civic Search',page_icon='🔎',layout='wide')
    st.title('Civic Search')
    # Repository layout: retrieval_index/ at root; config under src/ (or root).
    # Preserve compatibility with the existing local directory layout.
    folders=(PROJECT_ROOT,ROOT,Path.cwd(),PROJECT_ROOT/'data',SOURCE_DIR)
    index_dir=next((p/'retrieval_index' for p in folders if (p/'retrieval_index'/'chunks.jsonl').is_file() and (p/'retrieval_index'/'faiss.index').is_file()),None)
    config=next((p/'example_config.json' for p in (SOURCE_DIR,PROJECT_ROOT,ROOT,Path.cwd()) if (p/'example_config.json').is_file()),None)
    if index_dir is None or config is None:
        st.error('Could not locate retrieval_index (chunks.jsonl and faiss.index) or example_config.json. See the setup instructions.'); st.stop()
    @st.cache_resource(show_spinner=False)
    def runtime(): return Runtime(index_dir,config)
    messages=st.session_state.setdefault('efficient_messages',[])
    with st.sidebar:
        st.header('Search settings')
        ai_mode=st.radio('AI-assisted answers',('Off','On'),index=0,horizontal=True,key='civic_ai_mode',help='Off: structured extraction and optional source search without generative AI. On: enable the existing local Qwen model for general questions. No hosted API or API keys are used.')
        ai_enabled=ai_mode=='On'
        topic_override=st.text_input('Search topic (optional)',placeholder='Enter a topic')
        active=topic_override.strip() or st.session_state.get('efficient_topic','')
        st.caption('Current topic: '+(active or 'Not established'))
        search_only=st.checkbox('Search sources only',False,help='Rank original source passages without generating or verifying an answer. Uses the existing embedding model and index.')
        debug=st.checkbox('Show search diagnostics',False); log=st.checkbox('Save search history',True)
        if st.button('Clear conversation'):
            for k in ('efficient_messages','efficient_topic','efficient_pending','efficient_last'): st.session_state.pop(k,None)
            st.rerun()
    def render(row):
        if row['role']=='user': st.text(row['answer']); return
        if row.get('resolved_question') and row['resolved_question']!=row.get('question'): st.caption('Interpreted question: '+row['resolved_question'])
        st.markdown(row['answer'],unsafe_allow_html=False)
        kind,sources=visible_sources(row)
        if kind=='verified' and sources:
            with st.expander('Supporting source passages'):
                for u in sources: st.text(u['excerpt']); st.markdown('[Open source]('+u['url']+')')
        elif kind=='search' and sources:
            with st.expander('Source search results — not verified answers',expanded=True):
                st.caption('These are ranked research leads, not answers or verified evidence.')
                for u in sources[:8]:
                    st.text(u['text']); st.markdown('[Open source]('+u['url']+')')
        if 'ai_enabled' in row: st.caption('Source search' if row.get('source_search_only') else ('AI On' if row['ai_enabled'] else 'AI Off'))
        if debug: st.caption(f'{row.get("status")} · {row.get("route","none")} · {row.get("llm_calls",0)} Ollama calls · {row.get("elapsed_seconds","—")} s · {row.get("reason","")}')
    for m in messages:
        with st.chat_message(m['role']): render(m)
    q=st.chat_input('Ask a question about the indexed civic records')
    if q and q.strip():
        q=q.strip(); messages.append({'role':'user','answer':q})
        with st.chat_message('user'): st.text(q)
        resolved,topic,pending=resolve(q,active,st.session_state.get('efficient_pending',''))
        st.session_state['efficient_topic']=topic; st.session_state['efficient_pending']=pending
        with st.chat_message('assistant'):
            if resolved is None:
                row={'question':q,'status':'CLARIFICATION_REQUIRED','answer':'Which project or policy are you referring to?','llm_calls':0}
            else:
                try:
                    with st.spinner('Searching the indexed records…'):
                        rt=runtime()
                        with rt.lock: row=search(resolved,topic,rt,log=log,search_only=search_only,ai_enabled=ai_enabled)
                    row['resolved_question']=resolved; row['question']=q
                except Exception as exc:
                    row={'question':q,'status':'TECHNICAL_ERROR','answer':'The search could not complete reliably. This is a technical error, not a finding about the records.','reason':f'{type(exc).__name__}: {exc}','llm_calls':0}
            row.setdefault('ai_enabled',bool(ai_enabled and not search_only)); row.setdefault('source_search_only',bool(search_only))
            msg={'role':'assistant',**row}; messages.append(msg); st.session_state['efficient_last']=row; render(msg)
    if debug and st.session_state.get('efficient_last'):
        with st.expander('Latest query diagnostics'): st.json(st.session_state['efficient_last'])

if __name__=='__main__': app()
