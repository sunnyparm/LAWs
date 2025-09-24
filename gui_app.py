import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import networkx as nx
from matplotlib import cm
import matplotlib.font_manager as fm

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'  # Windows 기본 한글 폰트
plt.rcParams['axes.unicode_minus'] = False  # 마이너스 기호 깨짐 방지
from pathlib import Path
import webbrowser

class LawSearchGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("나홀로 소송을 준비하는 일반인을 위한 법률 정보 검색 시스템")
        self.root.geometry("1200x800")
        
        # 데이터 로드
        self.load_data()
        
        # GUI 구성
        self.setup_gui()
        
    def load_data(self):
        """데이터 로드"""
        BASE_DIR = Path(__file__).resolve().parent
        
        try:
            self.info_df = pd.read_excel(BASE_DIR/"data/budongsan.xlsx", engine='openpyxl')
            self.info2_df = pd.read_excel(BASE_DIR/"data/estate2.xlsx", engine='openpyxl')
            self.df_mapping = pd.read_excel(BASE_DIR/"data/wordmapping.xlsx", engine='openpyxl')
            self.df_mapping = self.df_mapping.dropna()
            self.stop_words_df = pd.read_excel(BASE_DIR/"data/stopwords.xlsx", engine='openpyxl')
            
            # 데이터 결합
            self.info_df = pd.concat([self.info2_df, self.info_df])
            self.info_df.reset_index(drop=True, inplace=True)
            
        except Exception as e:
            messagebox.showerror("오류", f"데이터 로드 중 오류가 발생했습니다: {str(e)}")
            
    def setup_gui(self):
        """GUI 구성"""
        # 메인 프레임
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 제목
        title_label = ttk.Label(main_frame, text="법률 정보 검색 시스템", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # 검색 입력 영역
        search_frame = ttk.LabelFrame(main_frame, text="사건 내용 입력", padding="10")
        search_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        self.search_text = scrolledtext.ScrolledText(search_frame, height=6, width=80)
        self.search_text.grid(row=0, column=0, columnspan=2, pady=(0, 10))
        
        search_button = ttk.Button(search_frame, text="검색", command=self.search_cases)
        search_button.grid(row=1, column=0, pady=(0, 0))
        
        # 결과 표시 영역
        results_frame = ttk.Frame(main_frame)
        results_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        
        # 왼쪽 패널 (검색 결과)
        left_panel = ttk.LabelFrame(results_frame, text="검색 결과", padding="10")
        left_panel.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 5))
        
        # 오른쪽 패널 (시각화)
        right_panel = ttk.LabelFrame(results_frame, text="네트워크 시각화", padding="10")
        right_panel.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(5, 0))
        
        # 검색 결과 리스트박스
        self.results_listbox = tk.Listbox(left_panel, height=15, width=60)
        self.results_listbox.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 스크롤바
        scrollbar = ttk.Scrollbar(left_panel, orient="vertical", command=self.results_listbox.yview)
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.results_listbox.configure(yscrollcommand=scrollbar.set)
        
        # 더블클릭 이벤트
        self.results_listbox.bind('<Double-1>', self.show_case_details)
        
        # 검색 결과 저장용 변수
        self.current_results = []
        
        # 시각화 영역
        self.setup_visualization(right_panel)
        
        # 하단 정보 패널
        info_frame = ttk.LabelFrame(main_frame, text="법률용어 변환 및 통계", padding="10")
        info_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
        
        self.info_text = scrolledtext.ScrolledText(info_frame, height=8, width=100)
        self.info_text.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
        # 그리드 가중치 설정
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(2, weight=1)
        results_frame.columnconfigure(0, weight=1)
        results_frame.columnconfigure(1, weight=1)
        results_frame.rowconfigure(0, weight=1)
        left_panel.columnconfigure(0, weight=1)
        left_panel.rowconfigure(0, weight=1)
        right_panel.columnconfigure(0, weight=1)
        right_panel.rowconfigure(0, weight=1)
        
    def setup_visualization(self, parent):
        """시각화 영역 설정"""
        self.fig, self.ax = plt.subplots(figsize=(6, 5))
        self.canvas = FigureCanvasTkAgg(self.fig, parent)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
    def tokenizer(self, raw_texts, pos=["Noun","Alpha","Verb","Number"], stop_words=None):
        """간단한 토크나이저 - 정규식 기반"""
        if stop_words is None:
            stop_words = list(self.stop_words_df.get("불용어"))
            
        # 한글, 영문, 숫자만 추출
        tokens = re.findall(r'[가-힣a-zA-Z0-9]+', raw_texts)
        
        # 불용어 제거 및 길이 필터링
        filtered_tokens = []
        for token in tokens:
            if (token not in stop_words and 
                len(token) > 1 and 
                not token.isdigit() and  # 순수 숫자 제외
                len(token) < 20):  # 너무 긴 토큰 제외
                filtered_tokens.append(token)
                
        return filtered_tokens
        
    def search_cases(self):
        """판례 검색"""
        query = self.search_text.get("1.0", tk.END).strip()
        if not query:
            messagebox.showwarning("경고", "검색할 내용을 입력해주세요.")
            return
            
        try:
            # 검색 실행
            results = self.perform_search(query)
            
            # 결과 표시
            self.display_results(results, query)
            
        except Exception as e:
            messagebox.showerror("오류", f"검색 중 오류가 발생했습니다: {str(e)}")
            
    def perform_search(self, query):
        """검색 로직 실행"""
        # 일반용어를 법률용어로 변환
        input_data = query
        law_to_original = []
        
        for idx, i in enumerate(self.df_mapping["일반용어"]):
            temp = i.split(",")
            for j in temp:
                if len(j.strip()) == 0:
                    continue
                if j.strip() in input_data:
                    input_data = input_data.replace(j.strip(), 
                        self.df_mapping["부동산관련 법률용어"].iloc[idx].split("(")[0])
                    law_to_original.append([j.strip(), 
                        self.df_mapping["부동산관련 법률용어"].iloc[idx].split("(")[0]])
        
        # 검색 데이터 추가
        temp_df = self.info_df.copy()
        input_df = pd.Series([0, "", "", input_data], 
                           index=["ID", "참조조문", "주문", "이유"])
        temp_df = pd.concat([temp_df, input_df.to_frame().T], ignore_index=True)
        
        posts = temp_df.get("이유")
        
        # TF-IDF 벡터화
        vectorize = TfidfVectorizer(
            tokenizer=self.tokenizer,
            min_df=10,
            sublinear_tf=True,
            stop_words=list(self.stop_words_df.get("불용어"))
        )
        
        X = vectorize.fit_transform(posts)
        
        # 코사인 유사도 계산
        cosine_result = {}
        target_id = 0
        x = temp_df[temp_df['ID'] == target_id].index[0]
        
        for y in range(len(temp_df)):
            try:
                cosine_result[temp_df['ID'].iloc[y]] = cosine_similarity(X[x], X[y])[0][0]
            except:
                continue
                
        # 유사도 순으로 정렬
        sorted_cosine_dic = sorted(cosine_result.items(), key=lambda x: x[1], reverse=True)
        
        # 결과 데이터 준비
        results = {
            'similar_cases': [],
            'related_laws': [],
            'verdict_stats': {'기각': 0, '승소': 0, '일부승소': 0},
            'law_mapping': law_to_original,
            'input_data': input_data,
            'network_data': []
        }
        
        # 상위 10개 판례 처리
        for i, (case_id, similarity) in enumerate(sorted_cosine_dic[:11]):
            if len(str(case_id)) < 5:  # 입력 데이터 제외
                continue
                
            case_info = temp_df[temp_df['ID'] == case_id].iloc[0]
            url = f"https://www.law.go.kr/precInfoP.do?mode=0&precSeq={case_id}&vSct=*"
            
            results['similar_cases'].append({
                'id': case_id,
                'title': case_info["이유"][:50] + "...",
                'full_content': case_info["이유"],  # 전체 내용 추가
                'verdict': case_info["주문"],  # 판결 내용 추가
                'ref_laws': str(case_info["참조조문"]),  # 참조조문 추가
                'url': url,
                'similarity': similarity
            })
            
            # 관련 법 조항
            try:
                ref_laws = str(case_info["참조조문"]).split(",")
                for law in ref_laws:
                    if law.strip() != "nan" and law.strip() and law.strip() != "None":
                        results['related_laws'].append(law.strip())
            except:
                pass  # 참조조문이 없는 경우 무시
            
            # 판결 결과 통계
            try:
                verdict = str(case_info["주문"])
                if '나머지 청구를 기각한다' in verdict or "나머지 항소를 기각한다" in verdict:
                    results['verdict_stats']['일부승소'] += 1
                elif "기각" in verdict:
                    results['verdict_stats']['기각'] += 1
                else:
                    results['verdict_stats']['승소'] += 1
            except:
                results['verdict_stats']['승소'] += 1  # 기본값
                
            results['network_data'].append((case_id, similarity))
        
        return results
        
    def display_results(self, results, query):
        """검색 결과 표시"""
        # 검색 결과 저장
        self.current_results = results['similar_cases']
        
        # 검색 결과 리스트 초기화
        self.results_listbox.delete(0, tk.END)
        
        # 유사 판례 표시
        for case in results['similar_cases']:
            self.results_listbox.insert(tk.END, 
                f"[{case['similarity']:.3f}] {case['title']}")
        
        # 정보 텍스트 업데이트
        self.info_text.delete("1.0", tk.END)
        
        info_content = f"검색어: {query}\n"
        info_content += f"변환된 법률용어: {results['input_data']}\n\n"
        
        if results['law_mapping']:
            info_content += "법률용어 변환:\n"
            for original, legal in results['law_mapping']:
                info_content += f"  {original} → {legal}\n"
            info_content += "\n"
        
        info_content += "관련 법 조항:\n"
        # 중복 제거 후 상위 10개
        unique_laws = list(set(results['related_laws']))[:10]
        for law in unique_laws:
            info_content += f"  • {law}\n"
        info_content += "\n"
        
        info_content += "예상 판결 결과 통계:\n"
        for verdict, count in results['verdict_stats'].items():
            info_content += f"  {verdict}: {count}건\n"
        
        self.info_text.insert("1.0", info_content)
        
        # 네트워크 시각화
        self.create_network_visualization(results['network_data'])
        
    def create_network_visualization(self, network_data):
        """네트워크 시각화 생성"""
        if len(network_data) < 2:
            return
            
        self.ax.clear()
        
        # 네트워크 그래프 생성
        G = nx.Graph()
        
        # 노드 추가
        for i, (case_id, similarity) in enumerate(network_data):
            G.add_node(i, label=f"Case {case_id}")
        
        # 간선 추가 (유사도 기반)
        for i in range(len(network_data)):
            for j in range(i+1, len(network_data)):
                weight = (network_data[i][1] + network_data[j][1]) / 2
                if weight > 0.1:  # 임계값 이상만 연결
                    G.add_edge(i, j, weight=weight)
        
        if G.number_of_nodes() == 0:
            self.ax.text(0.5, 0.5, '네트워크 데이터가 부족합니다', 
                        ha='center', va='center', transform=self.ax.transAxes)
            self.canvas.draw()
            return
        
        # 레이아웃 계산
        pos = nx.spring_layout(G, k=1, iterations=50)
        
        # 노드 그리기
        nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                              node_size=500, alpha=0.7)
        
        # 간선 그리기
        edges = G.edges()
        weights = [G[u][v]['weight'] for u, v in edges]
        nx.draw_networkx_edges(G, pos, width=weights, alpha=0.5)
        
        # 레이블 그리기
        labels = {i: f"C{network_data[i][0]}" for i in range(len(network_data))}
        nx.draw_networkx_labels(G, pos, labels, font_size=8)
        
        self.ax.set_title("판례 유사도 네트워크")
        self.ax.axis('off')
        
        self.canvas.draw()
        
    def show_case_details(self, event):
        """판례 상세 내용 보기"""
        selection = self.results_listbox.curselection()
        if not selection or not self.current_results:
            return
            
        # 선택된 판례 정보 가져오기
        selected_index = selection[0]
        if selected_index >= len(self.current_results):
            return
            
        case = self.current_results[selected_index]
        
        # 상세 보기 창 생성
        detail_window = tk.Toplevel(self.root)
        detail_window.title(f"판례 상세 정보 - ID: {case['id']}")
        detail_window.geometry("800x600")
        detail_window.resizable(True, True)
        
        # 메인 프레임
        main_frame = ttk.Frame(detail_window, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 제목
        title_label = ttk.Label(main_frame, text=f"판례 ID: {case['id']} (유사도: {case['similarity']:.3f})", 
                               font=("Arial", 12, "bold"))
        title_label.pack(pady=(0, 10))
        
        # 탭 위젯 생성
        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        # 판례 내용 탭
        content_frame = ttk.Frame(notebook)
        notebook.add(content_frame, text="판례 내용")
        
        content_text = scrolledtext.ScrolledText(content_frame, wrap=tk.WORD, height=15)
        content_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        content_text.insert("1.0", case['full_content'])
        content_text.config(state=tk.DISABLED)
        
        # 판결 내용 탭
        verdict_frame = ttk.Frame(notebook)
        notebook.add(verdict_frame, text="판결 내용")
        
        verdict_text = scrolledtext.ScrolledText(verdict_frame, wrap=tk.WORD, height=15)
        verdict_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        verdict_text.insert("1.0", case['verdict'])
        verdict_text.config(state=tk.DISABLED)
        
        # 참조조문 탭
        laws_frame = ttk.Frame(notebook)
        notebook.add(laws_frame, text="참조조문")
        
        laws_text = scrolledtext.ScrolledText(laws_frame, wrap=tk.WORD, height=15)
        laws_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        laws_text.insert("1.0", case['ref_laws'])
        laws_text.config(state=tk.DISABLED)
        
        # 버튼 프레임
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=(10, 0))
        
        # 웹 링크 열기 버튼
        link_button = ttk.Button(button_frame, text="웹에서 보기", 
                                command=lambda: webbrowser.open(case['url']))
        link_button.pack(side=tk.LEFT, padx=(0, 10))
        
        # 닫기 버튼
        close_button = ttk.Button(button_frame, text="닫기", 
                                 command=detail_window.destroy)
        close_button.pack(side=tk.RIGHT)

def main():
    root = tk.Tk()
    app = LawSearchGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
