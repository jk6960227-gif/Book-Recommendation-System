import streamlit as st
import pandas as pd
import pickle
import os

st.set_page_config(
    page_title="Book Recommendation System",
    page_icon="📚",
    layout="wide"
)

# Load trained model and dataset
@st.cache_resource
def load_data():
    with open("knn_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("book_features.pkl", "rb") as f:
        features = pickle.load(f)

    with open("books.pkl", "rb") as f:
        books = pickle.load(f)

    return model, features, books

st.markdown("""
<style>
.stApp {
    background-color: #f3f6fb;
}
.main-title {
    background: linear-gradient(135deg, #243B55, #141E30);
    padding: 35px;
    border-radius: 15px;
    color: white;
    text-align: center;
}
.book-card {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #dce3ed;
    margin-bottom: 15px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-title">
<h1>📚 Book Recommendation System</h1>
<p>Discover your next favourite book!</p>
</div>
""", unsafe_allow_html=True)

st.write("")

try:
    model, book_features, books = load_data()

    title_col = next(
        c for c in books.columns
        if "title" in c.lower()
    )

    author_col = next(
        c for c in books.columns
        if "author" in c.lower()
    )

    rating_col = next(
        (c for c in books.columns
         if "rating" in c.lower()),
        None
    )

    image_col = next(
        (c for c in books.columns
         if "image" in c.lower() and
         ("large" in c.lower() or c.lower().endswith("l"))),
        None
    )

    st.subheader("🔍 Find Similar Books")

    book_name = st.text_input(
        "Enter your favourite book title",
        placeholder="Example: Clara Callan"
    )

    if st.button("✨ Recommend Books", use_container_width=True):

        if book_name.strip():

            matches = books[
                books[title_col].astype(str).str.lower()
                == book_name.strip().lower()
            ]

            if not matches.empty:

                book_index = books.index.get_loc(matches.index[0])

                distances, indices = model.kneighbors(
                    book_features[book_index:book_index+1]
                )

                st.success("Here are your recommended books!")

                for i in indices[0]:
                    if i == book_index:
                        continue

                    book = books.iloc[i]

                    st.markdown('<div class="book-card">', unsafe_allow_html=True)

                    col1, col2 = st.columns([1, 3])

                    with col1:
                        if image_col and pd.notna(book[image_col]):
                            st.image(str(book[image_col]), width=120)
                        else:
                            st.write("📖")

                    with col2:
                        st.markdown(
                            f"### {book[title_col]}"
                        )
                        st.write(
                            f"**Author:** {book[author_col]}"
                        )

                        if rating_col:
                            st.write(
                                f"⭐ Rating: {book[rating_col]}"
                            )
                        else:
                            st.write("⭐ Rating: Not available in dataset")

                    st.markdown('</div>', unsafe_allow_html=True)

            else:
                st.warning("Book not found! Try another title.")

        else:
            st.warning("Please enter a book title.")

except FileNotFoundError:
    st.error(
        "Model files are missing. Please upload "
        "knn_model.pkl, book_features.pkl and books.pkl "
        "to the GitHub repository."
    )

except Exception as e:
    st.error(f"Error: {e}")
