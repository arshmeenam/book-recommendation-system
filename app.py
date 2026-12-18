import streamlit as st
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors

st.set_page_config(
    page_title="Athenaeum AI",
    page_icon="📚",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #243447);
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
.book-card {
    background: #26394d;
    padding: 20px;
    border-radius: 14px;
    margin-bottom: 15px;
    border: 1px solid #496078;
}
.stButton button {
    background-color: #d6a85c;
    color: #14202c;
    border-radius: 10px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    df = pd.read_csv("book_recommendation_small_dataset.csv")

    required = [
        "User_ID", "Book_ID", "Book_Title",
        "Genre", "Author", "Rating", "Description"
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError("Dataset columns missing: " + ", ".join(missing))

    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
    df["Rating"] = df["Rating"].fillna(df["Rating"].mean())

    for col in ["Book_Title", "Genre", "Author", "Description"]:
        df[col] = df[col].fillna("Unknown").astype(str)

    books = (
        df.groupby("Book_ID", as_index=False)
        .agg({
            "Book_Title": "first",
            "Genre": "first",
            "Author": "first",
            "Description": "first",
            "Rating": "mean"
        })
    )

    books["Content"] = (
        books["Book_Title"] + " " +
        books["Genre"] + " " +
        books["Author"] + " " +
        books["Description"]
    )

    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(books["Content"])
    content_similarity = cosine_similarity(tfidf_matrix)

    user_item = df.pivot_table(
        index="Book_ID",
        columns="User_ID",
        values="Rating",
        aggfunc="mean"
    ).fillna(0)

    user_item = user_item.reindex(books["Book_ID"], fill_value=0)

    knn = NearestNeighbors(metric="cosine", algorithm="brute")
    knn.fit(user_item)

    return df, books, content_similarity, user_item, knn


def recommend_books(selected_title, books, content_sim,
                    user_item, knn, number, genre):

    selected_index = books[
        books["Book_Title"] == selected_title
    ].index[0]

    content_scores = content_sim[selected_index]

    selected_vector = user_item.iloc[
        [selected_index]
    ].values

    distances, indices = knn.kneighbors(
        selected_vector,
        n_neighbors=len(books)
    )

    knn_scores = np.zeros(len(books))

    for distance, index in zip(distances[0], indices[0]):
        knn_scores[index] = 1 - distance

    rating_scores = (
        books["Rating"].values / 5
    )

    final_scores = (
        0.45 * content_scores +
        0.35 * knn_scores +
        0.20 * rating_scores
    )

    results = books.copy()
    results["Score"] = final_scores

    results = results[
        results["Book_Title"] != selected_title
    ]

    if genre != "All Genres":
        results = results[
            results["Genre"] == genre
        ]

    results = results.sort_values(
        "Score", ascending=False
    )

    return results.head(number)


def main():

    st.title("📚 Athenaeum AI")
    st.subheader("Your Personal AI Book Recommendation System")

    st.write(
        "Discover your next favourite book with intelligent "
        "hybrid recommendations."
    )

    try:
        df, books, content_sim, user_item, knn = load_data()

    except Exception as e:
        st.error(f"Dataset loading error: {e}")
        st.info(
            "Please upload book_recommendation_small_dataset.csv "
            "in the same GitHub repository as app.py."
        )
        return

    st.sidebar.title("⚙️ Recommendation Settings")

    number = st.sidebar.selectbox(
        "Number of Recommendations",
        [5, 10]
    )

    genres = ["All Genres"] + sorted(
        books["Genre"].unique().tolist()
    )

    genre = st.sidebar.selectbox(
        "Choose Genre",
        genres
    )

    st.sidebar.markdown("---")
    st.sidebar.write("Powered by KNN + TF-IDF + Cosine Similarity")

    st.markdown("### 🔍 Find Books You May Like")

    selected_title = st.selectbox(
        "Select a book you already like:",
        sorted(books["Book_Title"].unique())
    )

    if st.button("✨ Recommend Books"):

        recommendations = recommend_books(
            selected_title,
            books,
            content_sim,
            user_item,
            knn,
            number,
            genre
        )

        st.markdown("---")
        st.markdown("### 🌟 Recommended For You")

        if recommendations.empty:
            st.warning("No recommendations found for this genre.")
        else:
            for _, book in recommendations.iterrows():

                st.markdown(
                    f"""
                    <div class="book-card">
                        <h3>📖 {book['Book_Title']}</h3>
                        <p><b>Author:</b> {book['Author']}</p>
                        <p><b>Genre:</b> {book['Genre']}</p>
                        <p><b>Average Rating:</b> ⭐ {book['Rating']:.2f}/5</p>
                        <p>{book['Description']}</p>
                        <p><b>Why recommended?</b>
                        Similar content, reader preferences,
                        and book ratings.</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    st.markdown("---")
    st.caption("Athenaeum AI | Hybrid Book Recommendation Project")


if __name__ == "__main__":
    main()
