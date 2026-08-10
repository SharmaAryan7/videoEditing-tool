"""
caption_color_editor.py

PURPOSE:
Click-and-drag word selection + color palette for highlighting caption
words, built with Streamlit's st.components.v2 API.

WHY v2 INSTEAD OF v1:
The original version used components.v1.declare_component with a separate
index.html file, communicating via a hand-written iframe postMessage
protocol. That hit a "having trouble loading the component" error — v1's
static-file-serving + hand-rolled messaging is more fragile to get exactly
right. v2 mounts JS/CSS directly into the app's DOM (no iframe, no
directory to serve, no hand-written protocol) and gives us setStateValue()
built in to send data back to Python cleanly. This is the officially
documented, currently recommended way to write a plain-JS component like
this one.

USAGE:
    from caption_color_editor import caption_color_editor

    words = [{"text": "Hello", "start": 0.0, "end": 0.4}, ...]
    result = caption_color_editor(words, key="my_editor")
    # result is None until the user makes a selection, then becomes:
    # [{"index": 0, "text": "Hello", "start": 0.0, "end": 0.4, "color": "yellow"}, ...]
"""

import streamlit as st

_CSS = """
.cce-hint { color: #888; font-size: 12px; margin-bottom: 8px; }
.cce-palette { margin-bottom: 12px; display: flex; align-items: center; gap: 8px; }
.cce-swatch { width: 24px; height: 24px; border-radius: 6px; cursor: pointer; border: 1px solid rgba(0,0,0,0.2); }
.cce-transcript { line-height: 2.4; font-size: 16px; user-select: none; }
.cce-word { padding: 2px 3px; border-radius: 4px; cursor: pointer; }
"""

_JS = """
export default function(component) {
    const { data, parentElement, setStateValue } = component;
    const words = (data || []).map((w, i) => ({ ...w, index: i }));

    let isSelecting = false;
    let selectionStart = null;

    const container = document.createElement('div');
    parentElement.appendChild(container);

    const hint = document.createElement('div');
    hint.className = 'cce-hint';
    hint.textContent = 'Click and drag across words, then click a color to apply it. Click white to clear.';
    container.appendChild(hint);

    const palette = document.createElement('div');
    palette.className = 'cce-palette';
    const colorOptions = [
        ['yellow', '#FFD400'],
        ['red', '#FF4C4C'],
        ['green', '#4CAF50'],
        ['cyan', '#00BCD4'],
        ['orange', '#FF9800'],
        ['', '#ffffff'],
    ];
    colorOptions.forEach(([name, hex]) => {
        const sw = document.createElement('div');
        sw.className = 'cce-swatch';
        sw.style.background = hex;
        sw.title = name || 'Clear';
        sw.onclick = () => applyColor(name || null);
        palette.appendChild(sw);
    });
    container.appendChild(palette);

    const transcript = document.createElement('div');
    transcript.className = 'cce-transcript';
    container.appendChild(transcript);

    function render() {
        transcript.innerHTML = '';
        words.forEach((w) => {
            const span = document.createElement('span');
            span.className = 'cce-word';
            span.textContent = w.text + ' ';
            span.dataset.index = w.index;
            if (w.color) {
                span.style.color = w.color;
                span.style.fontWeight = '700';
            }
            span.addEventListener('mousedown', (e) => {
                e.preventDefault();
                isSelecting = true;
                selectionStart = w.index;
                highlightRange(w.index, w.index);
            });
            span.addEventListener('mouseenter', () => {
                if (isSelecting) highlightRange(selectionStart, w.index);
            });
            transcript.appendChild(span);
        });
    }

    function highlightRange(a, b) {
        const lo = Math.min(a, b), hi = Math.max(a, b);
        transcript.querySelectorAll('span').forEach((el) => {
            const idx = parseInt(el.dataset.index, 10);
            el.style.background = (idx >= lo && idx <= hi) ? '#cfe3ff' : '';
        });
    }

    function applyColor(color) {
        transcript.querySelectorAll('span').forEach((el) => {
            if (el.style.background) {
                const idx = parseInt(el.dataset.index, 10);
                words[idx].color = color;
            }
        });
        render();
        setStateValue('colors', words.map(w => ({
            index: w.index, text: w.text, start: w.start, end: w.end, color: w.color || null
        })));
    }

    const mouseUpHandler = () => { isSelecting = false; };
    document.addEventListener('mouseup', mouseUpHandler);

    render();

    // Cleanup: remove the global listener when this component instance
    // is torn down, so repeated reruns don't stack up duplicate listeners.
    return () => {
        document.removeEventListener('mouseup', mouseUpHandler);
    };
}
"""

_component = st.components.v2.component(
    "caption_color_editor",
    css=_CSS,
    js=_JS,
)


def caption_color_editor(words, key=None):
    """
    words: list of {"text": str, "start": float, "end": float} — plain,
           uncolored word entries (e.g. straight from generate_captions_from_audio).

    Returns None until the user makes at least one color selection. After
    that, returns the full word list with each word's current "color"
    field (str or None), reflecting every selection made so far.
    """
    result = _component(data=words, on_colors_change=lambda: None, key=key)
    if result is not None and getattr(result, "colors", None) is not None:
        return result.colors
    return None