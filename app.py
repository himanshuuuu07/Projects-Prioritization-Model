import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Page setup
st.set_page_config(page_title="Project Prioritization", layout="wide")
st.title("Procurement Project Prioritization")

# Upload CSV
uploaded_file = st.file_uploader("Upload your procurement project CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("📄 Uploaded Project Data")
    st.dataframe(df)

    required_columns = ['Budget (USD)', 'Lead Time (Days)', 'Supplier Risk', 'Strategic Importance', 'Cost Savings Potential']

    if all(col in df.columns for col in required_columns):
        # Encode categorical features
        label_encoders = {}
        for col in ['Supplier Risk', 'Strategic Importance', 'Cost Savings Potential']:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].fillna("Unknown").astype(str))
            label_encoders[col] = le

        # Check for Priority column
        if 'Priority' in df.columns:
            labeled_df = df[df['Priority'].notna()].copy()
            unlabeled_df = df[df['Priority'].isna()].copy()

            # Analysis Section
            st.subheader("📊 Project Data Analysis")
            st.markdown("Insights from labeled projects:")

            # Pie chart
            st.markdown("**Priority Distribution (Pie Chart):**")
            priority_counts = labeled_df['Priority'].value_counts()
            fig1, ax1 = plt.subplots(figsize=(4, 3))
            ax1.pie(priority_counts, labels=priority_counts.index, autopct='%1.1f%%', startangle=90)
            ax1.axis('equal')
            st.pyplot(fig1)

            # Box plot
            st.markdown("**Box Plot of Budget (USD) and Lead Time (Days):**")
            boxplot_cols = [col for col in ['Budget (USD)', 'Lead Time (Days)'] if col in labeled_df.columns]
            if boxplot_cols:
                fig2, ax2 = plt.subplots(figsize=(5, 3))
                sns.boxplot(data=labeled_df[boxplot_cols], ax=ax2)
                st.pyplot(fig2)
            else:
                st.warning("Budget (USD) and Lead Time (Days) columns not found for box plot.")

            # Bar chart
            st.markdown("**Average Budget (USD) by Priority:**")
            if 'Budget (USD)' in labeled_df.columns:
                avg_budget = labeled_df.groupby('Priority')['Budget (USD)'].mean().reset_index()
                fig3, ax3 = plt.subplots(figsize=(5, 3))
                sns.barplot(x='Priority', y='Budget (USD)', data=avg_budget, ax=ax3)
                st.pyplot(fig3)
            else:
                st.warning("Budget (USD) column not found for bar chart.")

            # Summary stats
            st.markdown("**Summary Statistics:**")
            st.dataframe(labeled_df[required_columns].describe())

            # Histogram
            st.markdown("**Lead Time (Days) Distribution:**")
            if 'Lead Time (Days)' in df.columns:
                fig4, ax4 = plt.subplots(figsize=(4, 2))
                sns.histplot(df['Lead Time (Days)'], bins=10, kde=True, ax=ax4)
                st.pyplot(fig4)
            else:
                st.warning("Lead Time (Days) column not found for histogram.")

            # Scatter plot
            if 'Budget (USD)' in labeled_df.columns and 'Lead Time (Days)' in labeled_df.columns and labeled_df['Priority'].notna().any():
                st.markdown("**Budget (USD) vs Lead Time (Days) by Priority:**")
                fig5, ax5 = plt.subplots(figsize=(5, 3))
                sns.scatterplot(data=labeled_df, x='Budget (USD)', y='Lead Time (Days)', hue='Priority', ax=ax5)
                st.pyplot(fig5)
            else:
                st.warning("Budget (USD) or Lead Time (Days) column not found for scatter plot.")

            # Heatmap
            st.markdown("**Feature Correlation Heatmap:**")
            fig6, ax6 = plt.subplots(figsize=(5, 3))
            corr = labeled_df[required_columns].corr()
            sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", ax=ax6)
            st.pyplot(fig6)

            # Model Training and Prediction
            if not labeled_df.empty:
                le_priority = LabelEncoder()
                labeled_df['Priority'] = le_priority.fit_transform(labeled_df['Priority'].astype(str))

                X_train = labeled_df[required_columns]
                y_train = labeled_df['Priority']
                model = RandomForestClassifier(random_state=42)
                model.fit(X_train, y_train)

                X_all = df[required_columns]
                predicted = model.predict(X_all)
                df['Predicted Priority'] = le_priority.inverse_transform(predicted)

                st.subheader("🔮 Predicted Priorities for All Projects")
                st.dataframe(df)

                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("Download Results", data=csv, file_name="prioritized_projects.csv", mime="text/csv")
            else:
                st.warning("No labeled projects found. Please provide priority for at least a few projects.")
        else:
            st.warning("Priority column not found. Please include it with values for the first few projects.")
    else:
        missing = [col for col in required_columns if col not in df.columns]
        st.error(f"Missing required columns: {', '.join(missing)}")
else:
    st.info("Please upload a CSV file to begin.")
