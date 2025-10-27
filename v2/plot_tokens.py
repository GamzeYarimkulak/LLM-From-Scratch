# Plot_dots fonksiyonu tanımı (Plotly ile)
import plotly.graph_objects as go
import plotly.offline

def plot_tokens(sentences_data, title, dims=[0, 1, 2]):
    """3D scatter plot çizer (Plotly ile)"""

    data = [
        go.Scatter3d(
            x=sentence_data["words"][:, dims[0]],
            y=sentence_data["words"][:, dims[1]],
            z=sentence_data["words"][:, dims[2]],
            mode="markers+text",
            marker=dict(
                size=10,
                color=sentence_data["color"]
            ),
            text=sentence_data["labels"],
            hoverinfo="text"
        ) for sentence_data in sentences_data
    ]
    
    layout = go.Layout(
        scene=dict(
            xaxis_title="hardness",
            yaxis_title="Brigthness",
            zaxis_title="Redness",
        ),
        title=title,
        width=1000,
        height=1000
    )
    
    fig = go.Figure(data=data, layout=layout)
    
    # Alternatif çözüm: show() kullan
    try:
        plotly.offline.iplot(fig)
    except:
        # Eğer iplot çalışmazsa, show() kullan
        fig.show()
