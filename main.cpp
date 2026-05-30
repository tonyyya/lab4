#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <set>
#include <algorithm>
#include <cmath>
#include <cctype>
#include <iomanip>

using namespace std;

string clean(string s) {
    transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return tolower(c); });
    s.erase(remove_if(s.begin(), s.end(), [](unsigned char c) { return !isalnum(c); }), s.end());
    return s;
}

vector<string> load_documents(const string& filename) {
    vector<string> files;
    ifstream in(filename);
    string line;
    while (getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) files.push_back(line);
    }
    return files;
}

int main() {
    cout << fixed << setprecision(4);

    vector<string> filenames = load_documents("documents.txt");
    int N = filenames.size();
    if (N == 0) {
        cerr << "No documents found in documents.txt" << endl;
        return 1;
    }

    struct DocInfo {
        string name;
        unordered_map<string, int> counts;
        int total_words = 0;
        int unique_words = 0;
        unordered_map<string, double> tf;
        unordered_map<string, double> tfidf;
    };
    vector<DocInfo> docs(N);
    unordered_map<string, int> doc_freq;

    for (int i = 0; i < N; i++) {
        docs[i].name = filenames[i];
        ifstream in(filenames[i]);
        if (!in.is_open()) continue;

        stringstream buffer;
        buffer << in.rdbuf();
        string text = buffer.str();
        
        stringstream words(text);
        string raw_word;
        set<string> unique_set;

        while (words >> raw_word) {
            string w = clean(raw_word);
            if (!w.empty()) {
                docs[i].counts[w]++;
                unique_set.insert(w);
            }
        }

        for (auto& p : docs[i].counts) docs[i].total_words += p.second;
        docs[i].unique_words = unique_set.size();
        for (auto& p : docs[i].counts) doc_freq[p.first]++;
    }

    unordered_map<string, double> idf;
    for (auto& p : doc_freq) idf[p.first] = log((double)N / p.second);

    for (int i = 0; i < N; i++) {
        if (docs[i].total_words == 0) continue;
        for (auto& p : docs[i].counts) {
            double tf_val = (double)p.second / docs[i].total_words;
            docs[i].tf[p.first] = tf_val;
            docs[i].tfidf[p.first] = tf_val * idf[p.first];
        }
    }

    string line;
    while (getline(cin, line)) {
        if (line.empty()) continue;
        stringstream ss(line);
        string cmd;
        ss >> cmd;
        transform(cmd.begin(), cmd.end(), cmd.begin(), [](unsigned char c){ return tolower(c); });

        if (cmd == "word") {
            string w;
            if (!(ss >> w)) { cout << "Error: missing argument for WORD\n\n"; continue; }
            w = clean(w);
            if (w.empty()) { cout << "Error: invalid word\n\n"; continue; }
            int df = doc_freq.count(w) ? doc_freq[w] : 0;
            cout << "Word: " << w << "\n";
            cout << "Documents total: " << N << "\n";
            cout << "Documents with word: " << df << "\n";
            cout << "IDF: " << (df > 0 ? idf[w] : 0.0) << "\n";
            cout << "Appears in:\n";
            for (int i = 0; i < N; i++) if (docs[i].counts.count(w)) cout << " - " << docs[i].name << "\n";
        }
        else if (cmd == "word_in_doc") {
            string w, dname;
            if (!(ss >> w >> dname)) { cout << "Error: missing arguments for WORD_IN_DOC\n\n"; continue; }
            w = clean(w);
            int idx = -1;
            for (int i = 0; i < N; i++) if (docs[i].name == dname) { idx = i; break; }
            cout << "Word: " << w << "\n";
            cout << "Document: " << dname << "\n";
            if (idx == -1) {
                cout << "Document not found\n";
            } else {
                int cnt = docs[idx].counts.count(w) ? docs[idx].counts[w] : 0;
                double tf_val = docs[idx].tf.count(w) ? docs[idx].tf[w] : 0.0;
                double tfidf_val = docs[idx].tfidf.count(w) ? docs[idx].tfidf[w] : 0.0;
                cout << "Count: " << cnt << "\n";
                cout << "TF: " << tf_val << "\n";
                cout << "TF-IDF: " << tfidf_val << "\n";
            }
        }
        else if (cmd == "doc") {
            string dname;
            if (!(ss >> dname)) { cout << "Error: missing argument for DOC\n\n"; continue; }
            int idx = -1;
            for (int i = 0; i < N; i++) if (docs[i].name == dname) { idx = i; break; }
            if (idx == -1) { cout << "Document not found\n\n"; continue; }
            cout << "Document: " << dname << "\n";
            cout << "Total words: " << docs[idx].total_words << "\n";
            cout << "Unique words: " << docs[idx].unique_words << "\n";
            cout << "Top words:\n";
            vector<pair<string, double>> sorted;
            for (auto& p : docs[idx].tfidf) sorted.push_back(p);
            sort(sorted.begin(), sorted.end(), [](const pair<string, double>& a, const pair<string, double>& b) {
                return a.second > b.second;
            });
            for (int i = 0; i < min(5, (int)sorted.size()); i++)
                cout << "  " << i + 1 << ". " << sorted[i].first << "(" << sorted[i].second << ")\n";
        }
        else if (cmd == "query") {
            vector<string> qwords;
            string w;
            while (ss >> w) {
                w = clean(w);
                if (!w.empty()) qwords.push_back(w);
            }
            if (qwords.empty()) { cout << "Error: missing query words\n\n"; continue; }
            cout << "Query:";
            for (auto& q : qwords) cout << " " << q;
            cout << "\n";
            vector<pair<string, double>> results;
            for (int i = 0; i < N; i++) {
                double score = 0.0;
                for (auto& q : qwords) if (docs[i].tfidf.count(q)) score += docs[i].tfidf[q];
                if (score > 0) results.push_back({docs[i].name, score});
            }
            sort(results.begin(), results.end(), [](const pair<string, double>& a, const pair<string, double>& b) {
                return a.second > b.second;
            });
            cout << "Results:\n";
            if (results.empty()) cout << "  No results\n";
            else for (size_t i = 0; i < results.size(); i++)
                cout << "  " << i + 1 << ". " << results[i].first << "(" << results[i].second << ")\n";
        } else {
            cout << "Unknown command\n\n";
        }
    }

    return 0;
}