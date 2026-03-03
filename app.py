import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from groq import Groq
import os
import seaborn as sns

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

st.title("GEN AI Auto Dashboard")

file = st.file_uploader("upload Csv", type = ["csv"])

if file:
	df = pd.read_csv(file)
	st.subheader("Dataset Preview")
	st.dataframe(df.head())
	
	st.subheader("Basic Statistics")
	st.write(df.describe())
	st.write("Number of rows : ", df.shape[0])
	st.write("Number of columns : ", df.shape[1])
	st.write("Number of missing values : ", df.isnull().sum())	

	summary_stats = df.describe().to_dict()
	

	prompt = f"""
	
	you are a Data Analyst.

	Dataset columns : {df.columns.tolist()}

	give 5 important business insight from this dataset using dataset summary from {summary_stats}
	Focus on:
	- Trends
	- Outliers
	- Correlations
	- Business risks
	- Revenue opportunities
	
	keep short and crispy bullet points"""

	response = client.chat.completions.create(model = "llama-3.1-8b-instant", messages = [{"role":"user", "content" : prompt}])

	insights  = response.choices[0].message.content

	st.subheader("AI Insights")

	st.write(insights)
	numeric_cols = df.select_dtypes(include="number").columns

	if len(numeric_cols) >= 2:

		x = st.selectbox("Select X axis", numeric_cols)

		y = st.selectbox("Select y axis", numeric_cols)


		fig, ax = plt.subplots()
		ax.scatter(df[x], df[y])

		ax.set_xlabel(x)
		ax.set_ylabel(y)
		st.subheader("Scatter plot")
		st.pyplot(fig)

		st.subheader("Correlation Heatmap")
		fig, ax = plt.subplots()
		correlation = df[numeric_cols].corr()

		sns.heatmap(correlation, annot = True)
		st.pyplot(fig)


	st.download_button(
		label = "Download Insights",
		data = insights,
		file_name = "ai_insights.txt",
		mime= "text/plain")


	from prophet import Prophet
	
	st.subheader("Forecasting")

	date_col = st.selectbox("Select date column ", df.columns)
	value_col = st.selectbox("select value column",numeric_cols)

	if st.button("Generate Forecasting"):
		
		forecast_df = df[[date_col, value_col]].dropna()
		forecast_df.columns = ["ds", "y"]
		forecast_df["ds"] = pd.to_datetime(forecast_df["ds"])
		forecast_df = forecast_df.sort_values("ds")
		model = Prophet()
		model.fit(forecast_df)

		future = model.make_future_dataframe(periods=30)
		forecast = model.predict(future)
		fig1 = model.plot(forecast)
		st.pyplot(fig1)





