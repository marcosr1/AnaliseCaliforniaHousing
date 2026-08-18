from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

dados = fetch_california_housing()
df = pd.DataFrame(dados.data, columns=dados.feature_names)
df['MedHouseVal'] = dados.target


# Inspeção Geral - E1 -------------------------------------------------------------
print("Informações do banco")
print(df.info()) # O banco de dados tem 20640 linhas e 8 colunas
print("")
print(df.head()) # Todos os valores sao float64
print("")
print(df.shape) # Não existe valores nulos
print("")
print(df.describe()) # A media da idade das casas é 28 anos
# Media populacional do bloco é 1425 e o bloco com menos pessoa tem 3 pessoas residentes 

# Dados Faltantes - E2 -------------------------------------------------------------
print("")
print(df.isnull().sum()) # Não existe nenhum dado nulo nesse banco de dados 

df["MedInc"] = df["MedInc"].fillna(df["MedInc"].median()) # Substitui pela mediana por que a mediana é mais robusta a outliers do que a media
df["HouseAge"] = df["HouseAge"].fillna(df["HouseAge"].mean()) # Substituindo valores nulos pela media da coluna HouseAge
limiteSuperior = df["Population"].quantile(0.95) # Identifiquei dois outliers na coluna Population
mediaFiltrada = df.loc[df["Population"] <= limiteSuperior, "Population"].mean() # Esses valores são muito maiores do que a media populacional do bloco, que é 1425.
df.loc[df["Population"] > limiteSuperior, "Population"] = mediaFiltrada # Por isso substitui eles pela media onde eles não são estão inclusos

# Normalização e Padronização - E3 -------------------------------------------------------------
x = pd.DataFrame(dados.data, columns=dados.feature_names) 
y = dados.target

x_train, x_test, y_train, y_test = (train_test_split(x, y, test_size=0.2, random_state=42))

scaler_mm = MinMaxScaler()
x_train_mm = scaler_mm.fit_transform(x_train)
x_test_mm = scaler_mm.transform(x_test)

scaler_std = StandardScaler()
x_train_std = scaler_std.fit_transform(x_train)
x_test_std = scaler_std.transform(x_test)

print("")
print("Treino MinMax(primeira 3 linhas)")
print(x_train_mm[:3])

print("")
print("Treino Z-score(primeira 3 linhas)")
print(x_train_std[:3])
print("")

#Histogramas e Outliers - E4 -------------------------------------------------------------
# Plot 1 - de dispersão entre idade dos imoveis e população
plt.figure(figsize=(10, 7))
plt.hexbin(df["HouseAge"], df["Population"], gridsize=40, cmap="YlOrRd", mincnt=1)
plt.colorbar(label="Numero de imoveis") # foi aqui que identifiquei dois valores muito acima da media na coluna "Population", normalizei usando a media da coluna.
plt.title("Relação Idade dos imoveis e População")
plt.xlabel("Idade do imovel")
plt.ylabel("População")
plt.savefig("Relação_entre_idade_imovel_População", dpi=300, bbox_inches="tight")
plt.tight_layout()

plt.figure(figsize=(6, 6))
sns.boxplot(y=df["Population"], color="red")
plt.title("Boxplot Population") 
plt.savefig("Boxplot_coluna_Population.png", dpi=300, bbox_inches="tight")
plt.tight_layout()

plt.figure(figsize=(6, 6))
sns.boxplot(y=df["MedInc"], color="red")
plt.title("Boxplot MedInc") # Substituiria pela mediana por que pega o valor do meio nao sendo influenciado pelos valores baixos ou altos, com isso nao destruiria a integridade do dado que foi extraido
plt.savefig("Boxplot_coluna_MedInc.png", dpi=300, bbox_inches="tight")
plt.tight_layout()

plt.figure(figsize=(6, 6))
sns.boxplot(y=df["AveRooms"], color="red")
plt.title("Boxplot AveRooms") # Esses dados tambem faria sentido usar a mediana no lugar dos outliers
plt.savefig("Boxplot_coluna_AveRooms.png", dpi=300, bbox_inches="tight")
plt.tight_layout()

plt.figure(figsize=(6, 6))
sns.boxplot(y=df["HouseAge"], color="red")
plt.title("Boxplot HouseAge") # Não identifiquei nenhum outlier nessa coluna
plt.savefig("Boxplot_coluna_HouseAge.png", dpi=300, bbox_inches="tight")
plt.tight_layout()

plt.figure(figsize=(6, 6))
sns.boxplot(y=df["MedHouseVal"], color="red")
plt.title("Boxplot MedHouseVal")
plt.savefig("Boxplot_coluna_MedHouseVal.png", dpi=300, bbox_inches="tight")
plt.tight_layout()

# Mapa de Correlação - E5 -------------------------------------------------------------
correlacao = df.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(correlacao, annot=True, cmap="coolwarm", vmin=-1, vmax=1, fmt=".2f", linewidths=0.5)
plt.title("Matriz de Correlação das Variáveis")
plt.tight_layout()
plt.savefig("heatmap_correlacao.png", dpi=300, bbox_inches="tight")
# Maior correlação que achei foi a AveRooms e AveBedrooms de 0.85, faz sentido por que o numero de quartos para dormir por pessoa cresce conforme o numero 
# de comodos cresce na casa 
# logo depois dessa vem a correlacao de MedInc e MedHouseVal com 0,69.

# Scatter Plot e Pairplot - E6 -------------------------------------------------------------
df["Faixa_Renda"] = pd.qcut(df["MedInc"], q=4, labels=["Baixa", "Médio-Baixa", "Médio-Alta", "Alta"]) # divisão de renda
# Scatter
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x="MedInc", y="MedHouseVal", hue="Faixa_Renda", palette="viridis", alpha=0.6)
plt.title("Relação entre Renda Media e o Valor do Imovel")
plt.xlabel("Renda Media")
plt.ylabel("Valor Medio do imovel")
plt.tight_layout()
plt.savefig("Scatter_renda_valor.png", dpi=300, bbox_inches="tight")

# Pairplot
features_pairplot = ["MedInc", "HouseAge", "AveRooms", "Population", "MedHouseVal"]
df_sample = df.sample(n=2000, random_state=42)
sns.pairplot( df_sample[features_pairplot], diag_kind="kde", plot_kws={"alpha": 0.4, "s": 15}, )
plt.savefig("pairplot_features.png", dpi=300, bbox_inches="tight")

plt.show()
