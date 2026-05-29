
"""
Generates three bibliometric figures for the dissertation:
  1. Publication timeline (bar chart by year)
  2. Author collaboration network
  3. Keyword co-occurrence map (bubble chart)
 
Run with:  python figures.py
Outputs:   figure1_timeline.png
           figure2_collaboration.png
           figure3_keywords.png
 
Requirements:
    pip install matplotlib networkx numpy
"""
 
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
from collections import defaultdict, Counter
 
# ── STYLE ────────────────────────────────────────────────────────────────────
PALETTE = ["#5FA7E3", "#F29C54", "#52C78A", "#B67CDE", "#E65C5C", "#83AFDF"]
GRAY = "#606060"
BG = "#FFFFFF"
 
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
})
 
# ── REFERENCE DATA ───────────────────────────────────────────────────────────
 
papers = [
    {
        "id": "Montgomery1998",
        "authors": ["Montgomery", "Zarnowitz", "Tsay", "Tiao"],
        "year": 1998,
        "title": "Forecasting the U.S. unemployment rate",
        "keywords": ["ARIMA", "unemployment", "non-linear", "SETAR", "forecasting"],
        "doi": "10.1080/01621459.1998.10473696",
    },
    {
        "id": "Gardner1985",
        "authors": ["Gardner", "McKenzie"],
        "year": 1985,
        "title": "Forecasting trends in time series",
        "keywords": ["Holt-Winters", "exponential smoothing", "seasonality", "forecasting"],
        "doi": "10.1287/mnsc.31.10.1237",
    },
    {
        "id": "Assimakopoulos2000",
        "authors": ["Assimakopoulos", "Nikolopoulos"],
        "year": 2000,
        "title": "The theta model",
        "keywords": ["Theta model", "decomposition", "forecasting", "M3 competition"],
        "doi": "10.1016/S0169-2070(00)00066-2",
    },
    {
        "id": "TiaoTsay1994",
        "authors": ["Tiao", "Tsay"],
        "year": 1994,
        "title": "Non-linear and adaptive modelling in time-series",
        "keywords": ["SETAR", "non-linear", "threshold", "autoregressive"],
        "doi": "10.1002/for.3980130206",
    },
    {
        "id": "Hochreiter1997",
        "authors": ["Hochreiter", "Schmidhuber"],
        "year": 1997,
        "title": "Long short-term memory",
        "keywords": ["LSTM", "deep learning", "neural network", "sequence modelling"],
        "doi": "10.1162/neco.1997.9.8.1735",
    },
    {
        "id": "Pesaran2001",
        "authors": ["Pesaran", "Shin", "Smith"],
        "year": 2001,
        "title": "Bounds testing approaches",
        "keywords": ["ARDL", "cointegration", "bounds testing", "multivariate"],
        "doi": "10.1002/jae.616",
    },
    {
        "id": "Diebold1995",
        "authors": ["Diebold", "Mariano"],
        "year": 1995,
        "title": "Comparing predictive accuracy",
        "keywords": ["Diebold-Mariano test", "forecast evaluation", "accuracy"],
        "doi": "10.1080/07350015.1995.10524599",
    },
    {
        "id": "Harvey1997",
        "authors": ["Harvey", "Leybourne", "Newbold"],
        "year": 1997,
        "title": "Testing the equality of prediction mean squared errors",
        "keywords": ["Diebold-Mariano test", "forecast evaluation", "small sample"],
        "doi": "10.1016/S0169-2070(96)00719-4",
    },
    {
        "id": "Claveria2007",
        "authors": ["Claveria", "Pons", "Ramos"],
        "year": 2007,
        "title": "Business and consumer expectations and macroeconomic forecasts",
        "keywords": ["unemployment", "business surveys", "forecasting", "Europe"],
        "doi": "10.1016/j.ijforecast.2006.04.004",
    },
    {
        "id": "Dinu2011",
        "authors": ["Dinu", "Socol", "Marinas"],
        "year": 2011,
        "title": "Okun's law in Romania",
        "keywords": ["Romania", "unemployment", "Okun's law", "cointegration"],
        "doi": None,
    },
    {
        "id": "Timmermann2006",
        "authors": ["Timmermann"],
        "year": 2006,
        "title": "Forecast combinations",
        "keywords": ["forecast combination", "ensemble", "accuracy", "forecasting"],
        "doi": "10.1016/S1574-0706(05)01004-9",
    },
    {
        "id": "Fischer2018",
        "authors": ["Fischer", "Krauss"],
        "year": 2018,
        "title": "Deep learning with LSTM for financial market predictions",
        "keywords": ["LSTM", "deep learning", "financial forecasting", "neural network"],
        "doi": "10.1016/j.ejor.2017.11.054",
    },
    {
        "id": "SiamiNamini2018",
        "authors": ["Siami-Namini", "Tavakoli", "Siami Namin"],
        "year": 2018,
        "title": "A comparison of ARIMA and LSTM in forecasting time series",
        "keywords": ["LSTM", "ARIMA", "time series", "forecasting"],
        "doi": "10.1109/ICMLA.2018.00227",
    },
    {
        "id": "Mursa2014",
        "authors": ["Mursa"],
        "year": 2014,
        "title": "The factors of the Romanian labour market",
        "keywords": ["Romania", "labour market", "unemployment", "structural factors"],
        "doi": "10.1016/j.sbspro.2014.08.252",
    },
    {
        "id": "Makridakis2020",
        "authors": ["Makridakis", "Spiliotis", "Assimakopoulos"],
        "year": 2020,
        "title": "The M4 competition",
        "keywords": ["M4 competition", "forecasting", "machine learning", "time series"],
        "doi": "10.1016/j.ijforecast.2019.04.014",
    },
    {
        "id": "Medeiros2021",
        "authors": ["Medeiros", "Vasconcelos", "Veiga", "Zilberman"],
        "year": 2021,
        "title": "Forecasting inflation: machine learning methods",
        "keywords": ["machine learning", "forecasting", "inflation", "Random Forest", "LASSO"],
        "doi": "10.1080/07350015.2019.1637745",
    },
    {
        "id": "Vrontos2021",
        "authors": ["Vrontos", "Galakis", "Vrontos"],
        "year": 2021,
        "title": "Modelling U.S. recessions using machine learning",
        "keywords": ["machine learning", "recession", "forecasting", "XGBoost"],
        "doi": "10.1016/j.ijforecast.2020.08.005",
    },
    {
        "id": "Coulombe2022",
        "authors": ["Coulombe", "Leroux", "Stevanovic", "Surprenant"],
        "year": 2022,
        "title": "How is machine learning useful for macroeconomic forecasting?",
        "keywords": ["machine learning", "macroeconomic forecasting", "boosting", "neural network"],
        "doi": "10.1002/jae.2910",
    },
    {
        "id": "Zhang2021",
        "authors": ["Zhang", "Wu", "Xu"],
        "year": 2021,
        "title": "Deep learning for predicting unemployment",
        "keywords": ["LSTM", "unemployment", "deep learning", "macroeconomic indicators"],
        "doi": "10.1016/j.eswa.2021.114754",
    },
    {
        "id": "Davidescu2021a",
        "authors": ["Davidescu", "Apostu", "Marin"],
        "year": 2021,
        "title": "Forecasting Romanian unemployment: univariate vs. multivariate",
        "keywords": ["Romania", "unemployment", "multivariate", "COVID-19", "forecasting"],
        "doi": "10.3390/ijerph182111165",
    },
    {
        "id": "Davidescu2021b",
        "authors": ["Davidescu", "Apostu", "Paul"],
        "year": 2021,
        "title": "Comparative analysis of univariate forecasting methods: Romanian unemployment",
        "keywords": ["Romania", "unemployment", "univariate", "Theta", "forecasting"],
        "doi": "10.3390/e23030325",
    },
    {
        "id": "Tursoy2019",
        "authors": ["Tursoy"],
        "year": 2019,
        "title": "ARDL bounds testing: financial openness and development",
        "keywords": ["ARDL", "bounds testing", "financial development", "emerging markets"],
        "doi": "10.1186/s40854-019-0126-3",
    },
]
 
# ── FIGURE 1: PUBLICATION TIMELINE ───────────────────────────────────────────
 
def fig1_timeline():
    year_counts = Counter(p["year"] for p in papers)
    years = sorted(year_counts)
    counts = [year_counts[y] for y in years]
 
    # category colours: pre-2010, 2010-2019, 2020+
    colors = []
    for y in years:
        if y < 2010:
            colors.append(PALETTE[0])
        elif y < 2020:
            colors.append(PALETTE[1])
        else:
            colors.append(PALETTE[2])
 
    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(years, counts, color=colors, edgecolor="white", linewidth=0.8, width=0.7)
 
    # value labels on bars
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                str(c), ha="center", va="bottom", fontsize=10, color="#333333")
 
    # ax.set_xlabel("Year of Publication", fontsize=12)
    # ax.set_ylabel("Number of Studies", fontsize=12)
    ax.set_xticks(years)
    ax.set_xticklabels(years,rotation=45, ha="right", fontsize=9)
    ax.set_ylim(0, max(counts) + 1.2)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
 
    legend_handles = [
        mpatches.Patch(color=PALETTE[0], label="Pre-2010"),
        mpatches.Patch(color=PALETTE[1], label="2010–2019"),
        mpatches.Patch(color=PALETTE[2], label="2020-Present"),
    ]
    ax.legend(handles=legend_handles, fontsize=12, loc="upper left", framealpha=0.8)
 
    fig.tight_layout()
    fig.savefig("bibliographic_overview/figure1_timeline.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved figure1_timeline.png")
 
 
# ── FIGURE 2: AUTHOR COLLABORATION NETWORK ───────────────────────────────────
 
def fig2_collaboration():
    G = nx.Graph()
 
    # add nodes and edges for co-authored papers
    for p in papers:
        authors = p["authors"]
        for a in authors:
            G.add_node(a)
        for i in range(len(authors)):
            for j in range(i + 1, len(authors)):
                if G.has_edge(authors[i], authors[j]):
                    G[authors[i]][authors[j]]["weight"] += 1
                else:
                    G.add_edge(authors[i], authors[j], weight=1)
 
    # remove isolates with degree 0 (single-author papers still show as nodes)
    # keep all — even solo authors are research nodes
 
    # layout: use a temporary central node to pull disconnected clusters 
    # inward, avoiding the default "hollow circle" layout
    G_temp = G.copy()
    G_temp.add_node("DUMMY_CENTER")
    for n in list(G.nodes()):
        G_temp.add_edge("DUMMY_CENTER", n, weight=0.03)
        
    pos = nx.spring_layout(G_temp, seed=42, k=2.0)
    del pos["DUMMY_CENTER"]
 
    # node size by degree centrality
    deg = dict(G.degree())
    node_sizes = [1000 + deg[n] * 500 for n in G.nodes()]
 
    # node colour by era (based on earliest paper)
    author_year = {}
    for p in papers:
        for a in p["authors"]:
            if a not in author_year or p["year"] < author_year[a]:
                author_year[a] = p["year"]
 
    node_colors = []
    for n in G.nodes():
        y = author_year.get(n, 2000)
        if y < 2010:
            node_colors.append(PALETTE[0])
        elif y < 2020:
            node_colors.append(PALETTE[1])
        else:
            node_colors.append(PALETTE[2])
 
    edge_widths = [G[u][v]["weight"] * 1.5 for u, v in G.edges()]
 
    fig, ax = plt.subplots(figsize=(13, 9))
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors, alpha=1.0, ax=ax)
    nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.45, edge_color=GRAY, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=12, font_color="#222222", ax=ax)
 
    ax.axis("off")
 
    legend_handles = [
        mpatches.Patch(color=PALETTE[0], label="Pre-2010"),
        mpatches.Patch(color=PALETTE[1], label="2010–2019"),
        mpatches.Patch(color=PALETTE[2], label="2020-Present"),
    ]
    ax.legend(handles=legend_handles, fontsize=14, loc="lower right", framealpha=0.8)
 
    fig.tight_layout()
    fig.savefig("bibliographic_overview/figure2_collaboration.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved figure2_collaboration.png")
 
 
# ── FIGURE 3: KEYWORD CO-OCCURRENCE MAP ─────────────────────────────────────
 
def fig3_keywords():
    # count keyword frequencies and co-occurrences
    kw_freq = Counter()
    cooc = defaultdict(int)
 
    for p in papers:
        kws = p["keywords"]
        for kw in kws:
            kw_freq[kw] += 1
        for i in range(len(kws)):
            for j in range(i + 1, len(kws)):
                pair = tuple(sorted([kws[i], kws[j]]))
                cooc[pair] += 1
 
    # keep only keywords appearing in ≥ 2 papers
    top_kws = {k for k, v in kw_freq.items() if v >= 2}
 
    G = nx.Graph()
    for kw in top_kws:
        G.add_node(kw, freq=kw_freq[kw])
 
    for (a, b), w in cooc.items():
        if a in top_kws and b in top_kws and w >= 1:
            G.add_edge(a, b, weight=w)
 
    # assign thematic cluster colours
    clusters = {
        "Classical models": {"Holt-Winters", "Theta model", "SETAR", "ARIMA", "exponential smoothing",
                              "decomposition", "threshold", "autoregressive", "seasonality", "M3 competition"},
        "Machine learning": {"machine learning", "Random Forest", "XGBoost", "LSTM", "deep learning",
                              "neural network", "boosting", "LASSO", "sequence modelling"},
        "Evaluation": {"forecasting", "forecast evaluation", "accuracy", "Diebold-Mariano test",
                       "forecast combination", "ensemble", "small sample", "M4 competition",
                       "time series", "non-linear"},
        "Romania / labour": {"Romania", "unemployment", "labour market", "structural factors",
                             "COVID-19", "Okun's law", "univariate", "multivariate"},
        "Multivariate / macro": {"ARDL", "cointegration", "bounds testing", "macroeconomic forecasting",
                                 "macroeconomic indicators", "inflation", "financial development",
                                 "emerging markets", "Europe", "business surveys"},
    }
    cluster_colors = {c: PALETTE[i] for i, c in enumerate(clusters)}
    node_color_map = {}
    for cluster, members in clusters.items():
        for m in members:
            if m in G.nodes():
                node_color_map[m] = cluster_colors[cluster]
    for n in G.nodes():
        if n not in node_color_map:
            node_color_map[n] = GRAY
 
    pos = nx.spring_layout(G, seed=7, k=4.5)
    node_sizes = [5000 + G.nodes[n]["freq"] * 2500 for n in G.nodes()]
    node_colors = [node_color_map[n] for n in G.nodes()]
    edge_widths = [G[u][v]["weight"] * 2.0 for u, v in G.edges()]
 
    fig, ax = plt.subplots(figsize=(18, 14))
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors, alpha=1.0, ax=ax)
    nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.35, edge_color=GRAY, ax=ax)
    
    # Wrap text for labels with multiple words
    custom_labels = {n: n.replace(" ", "\n") for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels=custom_labels, font_size=24, font_color="#1a1a1a", ax=ax)
 
    ax.axis("off")
 
    legend_handles = [mpatches.Patch(color=c, label=l) for l, c in cluster_colors.items()]
    ax.legend(handles=legend_handles, fontsize=18, loc="lower left", framealpha=0.85)
 
    fig.tight_layout()
    fig.savefig("bibliographic_overview/figure3_keywords.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved figure3_keywords.png")
 
 
# ── RUN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    fig1_timeline()
    fig2_collaboration()
    fig3_keywords()
    print("\nAll figures saved. Insert them into the Word document where placeholders appear.")