from IPython.display import HTML, display


def show_header(title, author, date, tag="Notebook"):
    """
    Display the MaLGa / University of Genoa notebook header.

    Parameters
    ----------
    title  : str  — main title shown in the centre (e.g. "Linear Regression")
    author : str  — your name  (e.g. "Mario Rossi")
    date   : str  — date string (e.g. "May 2026")
    tag    : str  — small label above the title, default "Notebook"
                    (e.g. "Lab 3", "Assignment 1", "Project")

    Usage
    -----
    from pikspy.notebook_header import show_header
    show_header("My Notebook Title", "Mario Rossi", "May 2026")
    show_header("My Notebook Title", "Mario Rossi", "May 2026", tag="Lab 3")
    """

    html = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');
    .nbh{{font-family:'IBM Plex Sans',sans-serif;background:#fff;border:1px solid #e8e8e8;
    border-radius:8px;overflow:hidden;box-sizing:border-box;width:100%;}}
    .nbh-top{{height:5px;background:#d93b35;}}
    .nbh-body{{display:grid;grid-template-columns:1fr 2fr 1fr;align-items:center;
    padding:24px 32px 20px;gap:12px;box-sizing:border-box;}}
    .nbh-col-left{{display:flex;align-items:center;justify-content:flex-start;}}
    .nbh-col-right{{display:flex;align-items:center;justify-content:flex-end;}}
    .nbh-center{{text-align:center;}}
    .nbh-tag{{font-size:10px;letter-spacing:.2em;text-transform:uppercase;
    color:#d93b35;font-weight:600;margin:0 0 6px;}}
    .nbh-title{{font-family:'Playfair Display',serif;font-size:26px;font-weight:600;
    color:#1a1a1a;margin:0;line-height:1.2;}}
    .nbh-div{{height:1px;background:#ebebeb;margin:0 32px;}}
    .nbh-meta{{display:grid;grid-template-columns:1fr 1fr 1fr;
    padding:10px 32px 16px;box-sizing:border-box;}}
    .nbh-meta-left{{font-size:12px;color:#888;text-align:left;}}
    .nbh-meta-center{{font-size:12px;color:#888;text-align:center;}}
    .nbh-meta-right{{font-size:12px;color:#888;text-align:right;}}
    .nbh-meta-left b,.nbh-meta-center b,.nbh-meta-right b{{color:#1a1a1a;font-weight:600;}}
    .nbh-bot{{height:3px;background:#1a1a1a;}}
    </style>

    <div class="nbh">
    <div class="nbh-top"></div>
    <div class="nbh-body">
        <div class="nbh-col-left">
        <img src="../assets/malga.jpg" alt="MaLGa logo" style="height:52px;max-width:100%;object-fit:contain;"/>
        </div>
        <div class="nbh-center">
        <p class="nbh-tag">{tag}</p>
        <h1 class="nbh-title">{title}</h1>
        </div>
        <div class="nbh-col-right">
        <img src="../assets/unige.jpg" alt="University of Genoa logo" style="height:52px;max-width:100%;object-fit:contain;"/>
        </div>
    </div>
    <div class="nbh-div"></div>
    <div class="nbh-meta">
        <div class="nbh-meta-left">Author: <b>{author}</b></div>
        <div class="nbh-meta-center">Date: <b>{date}</b></div>
        <div class="nbh-meta-right"><b>MaLGa · DIBRIS · University of Genoa</b></div>
    </div>
    <div class="nbh-bot"></div>
    </div>
    """
    display(HTML(html))