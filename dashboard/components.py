"""Reusable UI building blocks (HTML is single-line on purpose: markdown treats indented lines as code)."""
from __future__ import annotations
from contextlib import contextmanager
import itertools
import streamlit as st
from .theme import P

_ids = itertools.count()


def inject_css(css: str) -> None:
    st.markdown(css, unsafe_allow_html=True)


def hero(title: str, subtitle: str, chip: str, tags: list[str]) -> None:
    t = "".join(f'<span class="tag">{x}</span>' for x in tags)
    st.markdown(f'<div class="hero"><div class="chip">{chip}</div><h1>{title}</h1><p>{subtitle}</p><div class="tags">{t}</div></div>', unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "", c1: str = "rgba(25,211,176,.22)", c2: str = P["teal"], icon: str = "", trend: str | None = None) -> None:
    tr = f'<b class="{trend}">' if trend else "<b>"
    st.markdown(f'<div class="kpi" style="--c1:{c1};--c2:{c2}"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{tr}{sub}</b></div></div>', unsafe_allow_html=True)


def kpi_row(items: list[dict]) -> None:
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        with c: kpi(**it)


@contextmanager
def card(title: str = "", subtitle: str = ""):
    with st.container(key=f"card_{next(_ids)}"):
        if title: st.markdown(f'<div class="ct">{title}</div>' + (f'<div class="cs">{subtitle}</div>' if subtitle else ""), unsafe_allow_html=True)
        yield


def insight(head: str, text: str, color: str = P["teal"]) -> None:
    st.markdown(f'<div class="ins" style="--c:{color}"><div class="h">{head}</div><div class="t">{text}</div></div>', unsafe_allow_html=True)


def reco(n: int, text: str) -> None:
    st.markdown(f'<div class="reco"><div class="n">{n}</div><div class="b">{text}</div></div>', unsafe_allow_html=True)


def pill(text: str, kind: str = "ok") -> str:
    return f'<span class="pill {kind}">{text}</span>'


def side_title(text: str) -> None:
    st.markdown(f'<div class="sidehead">{text}</div>', unsafe_allow_html=True)
