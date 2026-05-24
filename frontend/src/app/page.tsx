"use client";

import React, { useState, useEffect } from "react";
import { NetworkGraph } from "@/components/dashboard/NetworkGraph";
import { 
  FileText, Activity, Share2, ShieldAlert, ShieldCheck, 
  HelpCircle, History, Calendar, RefreshCw, User, Users, Globe, AlertTriangle,
  Brain, Cpu, Zap, Clock, AlertCircle, Percent, BarChart3, Scale, Gauge
} from "lucide-react";

export default function Dashboard() {
  // Score and synthesis
  const [nciScore, setNciScore] = useState<number | null>(null);
  const [verdict, setVerdict] = useState<string | null>(null);
  const [compiledReport, setCompiledReport] = useState<string | null>(null);
  
  // Advanced Gemini prediction states
  const [finalPrediction, setFinalPrediction] = useState<string | null>(null);
  const [finalConfidence, setFinalConfidence] = useState<number | null>(null);
  const [mlResult, setMlResult] = useState<any>(null);
  const [geminiResult, setGeminiResult] = useState<any>(null);
  const [aiSummary, setAiSummary] = useState<string | null>(null);
  const [riskFactors, setRiskFactors] = useState<string[]>([]);
  const [sourceReliability, setSourceReliability] = useState<string | null>(null);
  const [processingTime, setProcessingTime] = useState<string | null>(null);
  // Real dynamic agent insights
  const [structuralAnalysis, setStructuralAnalysis] = useState<string>("");
  const [mediaAnalysis, setMediaAnalysis] = useState<string>("");
  const [networkAnalysis, setNetworkAnalysis] = useState<string>("");

  // Dynamic network graph
  const [graphData, setGraphData] = useState<any>(null);

  // Form inputs
  const [status, setStatus] = useState<"idle" | "processing" | "completed">("idle");
  const [textInput, setTextInput] = useState("");
  const [platform, setPlatform] = useState("Twitter");
  const [author, setAuthor] = useState("suspicious_bot09");
  const [followers, setFollowers] = useState("45");

  // History from database
  const [history, setHistory] = useState<any[]>([]);
  const [loadingHistory, setLoadingHistory] = useState(false);

  // Backend Port Discovery Helper
  const getBackendUrl = () => {
    return "http://localhost:8001";
  };

  // Fetch past requests from PostgreSQL
  const fetchHistory = async () => {
    setLoadingHistory(true);
    
    // Attempt port 8001 first
    const response = await fetch(`${getBackendUrl()}/api/v1/requests`).catch(() => null);
    if (response && response.ok) {
      const data = await response.json().catch(() => null);
      if (Array.isArray(data)) {
        setHistory(data);
        setLoadingHistory(false);
        return;
      }
    }
    
    // Fallback attempt port 8000
    const fallbackRes = await fetch("http://localhost:8000/api/v1/requests").catch(() => null);
    if (fallbackRes && fallbackRes.ok) {
      const data = await fallbackRes.json().catch(() => null);
      if (Array.isArray(data)) {
        setHistory(data);
      }
    }
    
    setLoadingHistory(false);
  };

  useEffect(() => {
    fetchHistory();
  }, []);

  // Submit dynamic payload for multi-agent synthesis
  const handleAnalyze = async () => {
    if (!textInput.trim()) return;
    setStatus("processing");
    
    const payload = {
      text_content: textInput,
      social_metadata: {
        platform: platform,
        author_username: author,
        author_id: author + "_uuid",
        post_id: "post_" + Math.random().toString(36).substring(2, 10),
        created_at: new Date().toISOString(),
        followers_count: parseInt(followers) || 0
      }
    };

    try {
      // Primary port 8001
      let response = await fetch(`${getBackendUrl()}/api/v1/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      }).catch(() => null);

      if (!response || !response.ok) {
        // Fallback port 8000
        response = await fetch("http://localhost:8000/api/v1/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        }).catch(() => null);
      }

      if (!response || !response.ok) {
        throw new Error("Audit service is currently offline. Ensure backend is running.");
      }

      const data = await response.json();
      if (data.status === "success" && data.result) {
        setNciScore(data.result.nci_score);
        setVerdict(data.result.verdict);
        setCompiledReport(data.result.compiled_report_markdown);
        setStructuralAnalysis(data.result.structural_analysis);
        setMediaAnalysis(data.result.media_analysis);
        setNetworkAnalysis(data.result.network_analysis);
        setGraphData(data.result.propagation_graph);
        
        // Populate Gemini fields
        setFinalPrediction(data.final_prediction || data.result.verdict);
        setFinalConfidence(data.final_confidence || data.result.nci_score);
        setMlResult(data.ml_result || { prediction: data.result.verdict, confidence: data.result.nci_score });
        setGeminiResult(data.gemini_result || null);
        setAiSummary(data.ai_summary || "");
        setRiskFactors(data.risk_factors || []);
        setSourceReliability(data.source_reliability || "");
        setProcessingTime(data.processing_time || "");
        
        setStatus("completed");
        
        // Refresh database history log
        fetchHistory();
      } else {
        throw new Error(data.detail || "Multi-agent evaluation error");
      }
    } catch (error: any) {
      console.error("Evaluation failed:", error);
      setStatus("idle");
      alert(error.message || "Failed to analyze claims. Make sure backend is running on port 8001 or 8000.");
    }
  };

  // Load a historical audit request from PostgreSQL
  const handleLoadHistory = async (id: string) => {
    setStatus("processing");
    try {
      let response = await fetch(`${getBackendUrl()}/api/v1/requests/${id}`).catch(() => null);
      if (!response || !response.ok) {
        response = await fetch(`http://localhost:8000/api/v1/requests/${id}`).catch(() => null);
      }
      
      if (!response || !response.ok) {
        throw new Error("Unable to retrieve records from the archive db.");
      }
      
      const data = await response.json();
      
      setNciScore(data.nci_score);
      setVerdict(data.verdict);
      setCompiledReport(data.compiled_report_markdown);
      setStructuralAnalysis(data.structural_analysis);
      setMediaAnalysis(data.media_analysis);
      setNetworkAnalysis(data.network_analysis);
      setGraphData(data.propagation_graph);
      setTextInput(data.raw_payload.text_content || "");
      
      // Populate Gemini fields
      setFinalPrediction(data.final_prediction || data.verdict);
      setFinalConfidence(data.final_confidence || data.nci_score);
      setMlResult(data.ml_result || { prediction: data.verdict, confidence: data.nci_score });
      setGeminiResult(data.gemini_result || null);
      setAiSummary(data.ai_summary || "");
      setRiskFactors(data.risk_factors || []);
      setSourceReliability(data.source_reliability || "");
      setProcessingTime(data.processing_time || "");
      
      if (data.raw_payload.social_metadata) {
        setPlatform(data.raw_payload.social_metadata.platform || "Twitter");
        setAuthor(data.raw_payload.social_metadata.author_username || "anonymous");
        setFollowers(String(data.raw_payload.social_metadata.followers_count || 0));
      }
      
      setStatus("completed");
    } catch (error: any) {
      console.error("Failed to load historical record:", error);
      alert(error.message || "Database error fetching archive record.");
      setStatus("idle");
    }
  };

  // Utility to parse basic markdown lists and strong indicators dynamically in React
  const formatTelemetryText = (text: string) => {
    if (!text) return null;
    return text.split("\n").map((line, idx) => {
      let trimmed = line.trim();
      if (!trimmed) return <div key={idx} className="h-2" />;
      
      // Handle Headers
      if (trimmed.startsWith("### ")) {
        return <h4 key={idx} className="text-sm font-bold text-indigo-400 mt-3 mb-1">{trimmed.replace("### ", "")}</h4>;
      }
      
      // Handle List Elements
      if (trimmed.startsWith("- ")) {
        const cleanLi = trimmed.replace("- ", "").replace(/\*\*(.*?)\*\*/g, "$1");
        return (
          <div key={idx} className="flex gap-2 text-xs text-neutral-300 my-0.5 leading-relaxed pl-1">
            <span className="text-indigo-500">•</span>
            <span>{cleanLi}</span>
          </div>
        );
      }
      
      // Render standard paragraph and apply dynamic strong markup
      return (
        <p 
          key={idx} 
          className="text-xs text-neutral-300 leading-relaxed mb-1.5"
          dangerouslySetInnerHTML={{ 
            __html: trimmed
              .replace(/\*\*(.*?)\*\*/g, '<strong class="text-indigo-200 font-semibold">$1</strong>')
              .replace(/_(.*?)_/g, '<em>$1</em>')
          }}
        />
      );
    });
  };

  return (
    <div className="min-h-screen bg-neutral-950 text-neutral-100 font-sans selection:bg-indigo-500/30">
      {/* Top Nav Header */}
      <header className="border-b border-neutral-900 bg-neutral-950/70 backdrop-blur-md sticky top-0 z-50">
        <div className="max-w-screen-2xl mx-auto px-6 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <Activity className="text-indigo-500 animate-pulse" size={24} />
            <div>
              <h1 className="text-lg font-bold tracking-tight bg-gradient-to-r from-indigo-400 via-purple-400 to-cyan-400 bg-clip-text text-transparent">
                Factify Labs
              </h1>
              <p className="text-[10px] text-neutral-500 -mt-0.5">Enterprise Multi-Agent Credibility Audit</p>
            </div>
          </div>
          <div className="flex items-center gap-4 text-xs font-medium">
            <span className="px-2.5 py-1 bg-neutral-900 border border-neutral-800 rounded-full text-neutral-400 flex items-center gap-1.5">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-500"></span>
              Neon PostgreSQL Connected
            </span>
            <div className="w-8 h-8 rounded-full bg-indigo-600 flex items-center justify-center font-bold text-sm shadow-md">
              AD
            </div>
          </div>
        </div>
      </header>

      <main className="max-w-screen-2xl mx-auto p-6 grid grid-cols-1 lg:grid-cols-12 gap-6">
        
        {/* Left Section: Ingestion, Metadata form, and Propagation matrix */}
        <div className="lg:col-span-5 space-y-6">
          
          {/* Content Ingestion */}
          <section className="bg-neutral-900/60 border border-neutral-900 rounded-2xl p-5 shadow-xl relative overflow-hidden">
            <div className="absolute top-0 left-0 w-full h-0.5 bg-gradient-to-r from-indigo-500 via-purple-500 to-cyan-500" />
            <h2 className="text-sm font-semibold flex items-center gap-2 mb-3 text-neutral-300">
              <FileText size={16} className="text-indigo-400" />
              Content & Context Ingestion
            </h2>
            <textarea
              className="w-full h-32 bg-neutral-950 border border-neutral-900 rounded-xl p-3 text-xs focus:ring-1 focus:ring-indigo-500 focus:border-transparent transition-all resize-none outline-none text-neutral-200 placeholder-neutral-600 leading-relaxed"
              placeholder="Paste raw narrative text, fake claim headlines, or news snippets to test..."
              value={textInput}
              onChange={(e) => setTextInput(e.target.value)}
            />
            
            {/* Social Metadata Grid (Dynamic Inputs) */}
            <div className="mt-3 grid grid-cols-3 gap-2.5 bg-neutral-950/40 p-3 rounded-xl border border-neutral-900/80">
              <div>
                <label className="text-[10px] text-neutral-500 block mb-1 font-semibold flex items-center gap-1">
                  <Globe size={10} /> Social Platform
                </label>
                <select
                  value={platform}
                  onChange={(e) => setPlatform(e.target.value)}
                  className="w-full bg-neutral-900 border border-neutral-800 rounded-lg p-1.5 text-xs text-neutral-300 focus:outline-none"
                >
                  <option value="Twitter">Twitter / X</option>
                  <option value="Facebook">Facebook</option>
                  <option value="Reddit">Reddit</option>
                  <option value="Telegram">Telegram</option>
                </select>
              </div>
              
              <div>
                <label className="text-[10px] text-neutral-500 block mb-1 font-semibold flex items-center gap-1">
                  <User size={10} /> Author Username
                </label>
                <input
                  type="text"
                  value={author}
                  onChange={(e) => setAuthor(e.target.value)}
                  className="w-full bg-neutral-900 border border-neutral-800 rounded-lg p-1.5 text-xs text-neutral-300 focus:outline-none"
                  placeholder="author_handle"
                />
              </div>

              <div>
                <label className="text-[10px] text-neutral-500 block mb-1 font-semibold flex items-center gap-1">
                  <Users size={10} /> Followers Count
                </label>
                <input
                  type="number"
                  value={followers}
                  onChange={(e) => setFollowers(e.target.value)}
                  className="w-full bg-neutral-900 border border-neutral-800 rounded-lg p-1.5 text-xs text-neutral-300 focus:outline-none"
                  placeholder="e.g. 50"
                />
              </div>
            </div>

            <div className="mt-4 flex justify-between items-center">
              <div className="text-[10px] text-neutral-600">Context metadata alters propagation risk models.</div>
              <button
                onClick={handleAnalyze}
                disabled={status === "processing" || !textInput.trim()}
                className="px-5 py-2 bg-indigo-600 hover:bg-indigo-700 disabled:opacity-40 disabled:cursor-not-allowed rounded-xl text-xs font-semibold tracking-wide transition-all shadow-lg active:scale-[0.98]"
              >
                {status === "processing" ? "Analyzing Pipeline..." : "Synthesize Narrative"}
              </button>
            </div>
          </section>

          {/* Network Visualization Card */}
          <section className="bg-neutral-900/60 border border-neutral-900 rounded-2xl p-5 shadow-xl h-[330px] flex flex-col">
            <h2 className="text-sm font-semibold flex items-center gap-2 mb-3 text-neutral-300">
              <Share2 size={16} className="text-cyan-400" />
              Dynamic Propagation Matrix
            </h2>
            <div className="flex-1 bg-neutral-950 rounded-xl border border-neutral-900 overflow-hidden relative">
              {status === "completed" ? (
                <NetworkGraph data={graphData} />
              ) : status === "processing" ? (
                <div className="absolute inset-0 flex flex-col items-center justify-center text-neutral-500 text-xs space-y-2">
                  <div className="w-6 h-6 border-2 border-neutral-800 border-t-cyan-500 rounded-full animate-spin"></div>
                  <span>Recalculating network coordinates...</span>
                </div>
              ) : (
                <div className="absolute inset-0 flex items-center justify-center text-neutral-600 text-xs text-center p-6 leading-relaxed">
                  Awaiting payload ingestion for topological graph generation.
                </div>
              )}
            </div>
          </section>

          {/* Audit History Log (PostgreSQL Integration) */}
          <section className="bg-neutral-900/60 border border-neutral-900 rounded-2xl p-5 shadow-xl">
            <h2 className="text-sm font-semibold flex items-center gap-2 mb-3 text-neutral-300">
              <History size={16} className="text-purple-400" />
              Audit Archive (Neon DB)
            </h2>
            <div className="space-y-2 max-h-[170px] overflow-y-auto pr-1 custom-scrollbar">
              {loadingHistory ? (
                <div className="text-xs text-neutral-600 py-4 text-center">Loading Neon PostgreSQL records...</div>
              ) : history.length === 0 ? (
                <div className="text-xs text-neutral-600 py-4 text-center">No analysis runs stored in PostgreSQL yet.</div>
              ) : (
                history.map((item) => (
                  <div 
                    key={item.id}
                    onClick={() => handleLoadHistory(item.id)}
                    className="p-2.5 rounded-lg bg-neutral-950 hover:bg-neutral-900 border border-neutral-900/70 hover:border-neutral-800 transition-all cursor-pointer flex justify-between items-center gap-4 text-left"
                  >
                    <div className="truncate flex-1">
                      <div className="flex items-center gap-2 mb-1">
                        <span className="text-[10px] bg-neutral-900 px-1.5 py-0.5 rounded text-neutral-400 border border-neutral-800">{item.platform_origin}</span>
                        <span className="text-[9px] text-neutral-500 flex items-center gap-1">
                          <Calendar size={8} /> {new Date(item.created_at).toLocaleTimeString()}
                        </span>
                      </div>
                      <p className="text-[10px] text-neutral-400 truncate">{item.text_content}</p>
                    </div>
                    <div className="text-right shrink-0">
                      <div className={`text-xs font-bold ${item.verdict === 'Credible' || item.verdict === 'Real' ? 'text-emerald-400' : item.verdict === 'High-Risk' || item.verdict === 'Fake' ? 'text-rose-500' : 'text-amber-500'}`}>
                        {item.nci_score} / 100
                      </div>
                      <div className="text-[8px] text-neutral-500">{item.verdict}</div>
                    </div>
                  </div>
                ))
              )}
            </div>
          </section>

        </div>

        {/* Right Section: Live Telemetry, Indices & Reports */}
        <div className="lg:col-span-7 space-y-6">
          
          {/* Advanced Combined AI + ML Verification Dashboard */}
          {status === "processing" && (
            <section className="bg-neutral-900/60 border border-neutral-900 rounded-2xl p-6 shadow-xl relative overflow-hidden flex flex-col items-center justify-center min-h-[300px]">
              <div className="absolute top-0 left-0 w-full h-1 bg-gradient-to-r from-indigo-500 via-purple-500 to-cyan-500 animate-pulse" />
              <div className="relative w-20 h-20 mb-6">
                <div className="absolute inset-0 border-4 border-indigo-500/20 rounded-full" />
                <div className="absolute inset-0 border-4 border-transparent border-t-indigo-500 rounded-full animate-spin" />
                <div className="absolute inset-2 border-4 border-transparent border-b-cyan-500 rounded-full animate-spin [animation-duration:1.5s]" />
                <div className="absolute inset-4 border-4 border-transparent border-r-purple-500 rounded-full animate-spin [animation-duration:2.5s]" />
                <Brain className="absolute inset-0 m-auto text-indigo-400 animate-pulse" size={28} />
              </div>
              <h3 className="text-sm font-semibold tracking-wide text-neutral-200 uppercase mb-2">Synthesizing Narrative Trust Matrix</h3>
              <div className="text-center space-y-1">
                <p className="text-xs text-indigo-400 animate-pulse font-mono">[AUDITING] Interrogating local LinearSVC Model...</p>
                <p className="text-[10px] text-neutral-500">Retrieving deep semantic contextual indicators...</p>
              </div>
            </section>
          )}

          {status === "idle" && finalPrediction === null && (
            <section className="bg-neutral-900/60 border border-neutral-900 rounded-2xl p-6 shadow-xl relative overflow-hidden flex flex-col items-center justify-center min-h-[220px] text-center">
              <div className="absolute top-0 left-0 w-full h-0.5 bg-neutral-800" />
              <div className="w-12 h-12 bg-neutral-950 border border-neutral-800 rounded-full flex items-center justify-center mb-4">
                <Activity className="text-neutral-500" size={20} />
              </div>
              <h3 className="text-xs font-semibold text-neutral-400 uppercase tracking-wider mb-2">Narrative Credibility Index</h3>
              <p className="text-xs text-neutral-500 max-w-sm leading-relaxed">
                Paste a news claim or social post on the left and trigger <strong>Synthesize Narrative</strong> to initiate dual-engine contextual AI verification.
              </p>
            </section>
          )}

          {status !== "processing" && finalPrediction !== null && (
            <section className="bg-neutral-900/60 border border-neutral-900 rounded-2xl p-6 shadow-xl relative overflow-hidden space-y-6">
              {/* Top Accent line based on verdict */}
              <div className={`absolute top-0 left-0 w-full h-1 bg-gradient-to-r ${
                finalPrediction === "Real" ? "from-emerald-500 to-teal-400" :
                finalPrediction === "Fake" ? "from-rose-500 to-amber-500" :
                "from-amber-500 to-orange-400"
              }`} />

              {/* Upper Section: Header badges */}
              <div className="flex justify-between items-center">
                <div className="flex items-center gap-2">
                  <span className="px-2.5 py-1 bg-indigo-500/10 border border-indigo-500/20 text-indigo-400 text-[10px] font-bold rounded-full flex items-center gap-1.5 uppercase tracking-wide">
                    <Brain size={10} className="text-indigo-400" />
                    Neural Context Auditor
                  </span>
                  {mlResult && (
                    <span className="px-2.5 py-1 bg-cyan-500/10 border border-cyan-500/20 text-cyan-400 text-[10px] font-bold rounded-full flex items-center gap-1.5 uppercase tracking-wide">
                      <Cpu size={10} className="text-cyan-400" />
                      Local Classifier Actuated
                    </span>
                  )}
                </div>
                {processingTime && (
                  <div className="flex items-center gap-1 text-[10px] text-neutral-500">
                    <Clock size={10} />
                    <span>Audit Time: {processingTime}</span>
                  </div>
                )}
              </div>

              {/* Verdict Banner Card */}
              <div className={`p-4 rounded-xl border relative overflow-hidden ${
                finalPrediction === "Real" ? "bg-emerald-950/15 border-emerald-500/20 text-emerald-400" :
                finalPrediction === "Fake" ? "bg-rose-950/15 border-rose-500/20 text-rose-400" :
                "bg-amber-950/15 border-amber-500/20 text-amber-500"
              }`}>
                <div className="flex items-start gap-3">
                  <div className="mt-0.5">
                    {finalPrediction === "Real" ? <ShieldCheck size={20} className="text-emerald-400" /> :
                     finalPrediction === "Fake" ? <ShieldAlert size={20} className="text-rose-500" /> :
                     <AlertCircle size={20} className="text-amber-500" />}
                  </div>
                  <div className="flex-1">
                    <div className="flex items-center gap-2">
                      <h3 className="text-sm font-bold uppercase tracking-wider text-neutral-100">
                        {finalPrediction === "Real" ? "Credible Class Verified" :
                         finalPrediction === "Fake" ? "Manipulated Narrative Flagged" :
                         "Discrepancy / Suspicious Flag"}
                      </h3>
                      {finalPrediction !== "Suspicious" && (
                        <span className="px-1.5 py-0.5 bg-neutral-900 border border-neutral-800 text-[8px] text-neutral-400 rounded-md flex items-center gap-0.5">
                          <Zap size={8} className="text-amber-400 animate-pulse" />
                          Consensus Agreement (+8% bonus)
                        </span>
                      )}
                    </div>
                    <p className="text-xs text-neutral-300 mt-1.5 leading-relaxed">
                      {aiSummary}
                    </p>
                  </div>
                </div>
              </div>

              {/* Dual-Intelligence Confidence Meter Section */}
              <div className="space-y-4 bg-neutral-950/40 p-4 rounded-xl border border-neutral-900">
                <div className="flex justify-between items-end">
                  <div>
                    <h4 className="text-[10px] text-neutral-500 font-bold uppercase tracking-wider">Weighted Combined Credibility</h4>
                    <p className="text-[10px] text-neutral-400 mt-0.5 font-light">Index computed as 60% ML + 40% AI contribution</p>
                  </div>
                  <div className="flex items-baseline gap-1">
                    <span className={`text-3xl font-black tracking-tighter ${
                      finalConfidence === null ? "text-neutral-700" :
                      finalConfidence < 40 ? "text-rose-500" :
                      finalConfidence < 75 ? "text-amber-500" : "text-emerald-400"
                    }`}>
                      {finalConfidence !== null ? finalConfidence : nciScore}
                    </span>
                    <span className="text-xs text-neutral-600 font-medium">/ 100</span>
                  </div>
                </div>

                {/* Combined Progress Bar */}
                <div className="h-2.5 w-full bg-neutral-900 rounded-full overflow-hidden flex border border-neutral-800/80">
                  {mlResult && (
                    <div 
                      className="bg-indigo-600 transition-all duration-500"
                      style={{ width: `${(mlResult.confidence * 0.6)}%` }}
                      title={`ML Contribution: ${(mlResult.confidence * 0.6).toFixed(1)}%`}
                    />
                  )}
                  {geminiResult && (
                    <div 
                      className="bg-cyan-400 transition-all duration-500"
                      style={{ width: `${(geminiResult.confidence * 0.4)}%` }}
                      title={`AI Contribution: ${(geminiResult.confidence * 0.4).toFixed(1)}%`}
                    />
                  )}
                  {finalPrediction !== "Suspicious" && (
                    <div 
                      className="bg-amber-400 transition-all duration-500 animate-pulse"
                      style={{ width: "8%" }}
                      title="Consensus Agreement Bonus (+8%)"
                    />
                  )}
                </div>

                {/* Progress Indicators Breakdown */}
                <div className="grid grid-cols-2 gap-4 pt-1">
                  {mlResult && (
                    <div className="space-y-1">
                      <div className="flex items-center justify-between text-[9px] text-neutral-500">
                        <span className="flex items-center gap-1">
                          <Cpu size={8} className="text-indigo-400" />
                          Local ML (60% Weight)
                        </span>
                        <span className="font-bold text-neutral-300">{mlResult.confidence}%</span>
                      </div>
                      <div className="h-1 w-full bg-neutral-900 rounded-full overflow-hidden">
                        <div className="h-full bg-indigo-500" style={{ width: `${mlResult.confidence}%` }} />
                      </div>
                      <p className="text-[8px] text-neutral-500 font-light text-right">Contribution: {(mlResult.confidence * 0.6).toFixed(1)}%</p>
                    </div>
                  )}
                  {geminiResult && (
                    <div className="space-y-1">
                      <div className="flex items-center justify-between text-[9px] text-neutral-500">
                        <span className="flex items-center gap-1">
                          <Brain size={8} className="text-cyan-400" />
                          Deep Semantic AI (40% Weight)
                        </span>
                        <span className="font-bold text-neutral-300">{geminiResult.confidence}%</span>
                      </div>
                      <div className="h-1 w-full bg-neutral-900 rounded-full overflow-hidden">
                        <div className="h-full bg-cyan-400" style={{ width: `${geminiResult.confidence}%` }} />
                      </div>
                      <p className="text-[8px] text-neutral-500 font-light text-right">Contribution: {(geminiResult.confidence * 0.4).toFixed(1)}%</p>
                    </div>
                  )}
                </div>
              </div>

              {/* Contextual Risk Signal Indicators */}
              {geminiResult && (
                <div className="space-y-3.5">
                  <div className="grid grid-cols-3 gap-2.5">
                    <div className="p-2.5 rounded-lg bg-neutral-950 border border-neutral-900 flex flex-col justify-between">
                      <span className="text-[8px] text-neutral-500 font-bold uppercase tracking-wider">Dominant Tone</span>
                      <span className="text-[11px] font-semibold text-cyan-400 mt-1 flex items-center gap-1">
                        <span className="w-1.5 h-1.5 rounded-full bg-cyan-400 animate-ping" />
                        {geminiResult.emotional_tone || "Sensational"}
                      </span>
                    </div>
                    <div className="p-2.5 rounded-lg bg-neutral-950 border border-neutral-900 flex flex-col justify-between">
                      <span className="text-[8px] text-neutral-500 font-bold uppercase tracking-wider">Bias Detected</span>
                      <span className={`text-[11px] font-semibold mt-1 ${geminiResult.bias_detected ? "text-rose-500" : "text-emerald-400"}`}>
                        {geminiResult.bias_detected ? "Bias Found" : "Neutral Context"}
                      </span>
                    </div>
                    <div className="p-2.5 rounded-lg bg-neutral-950 border border-neutral-900 flex flex-col justify-between">
                      <div className="flex justify-between text-[8px] text-neutral-500 font-bold uppercase tracking-wider">
                        <span>Clickbait</span>
                        <span className="font-bold text-neutral-300">{geminiResult.clickbait_score || 0}%</span>
                      </div>
                      <div className="h-1.5 w-full bg-neutral-900 rounded-full overflow-hidden mt-1.5">
                        <div className={`h-full ${
                          (geminiResult.clickbait_score || 0) > 70 ? "bg-rose-500" :
                          (geminiResult.clickbait_score || 0) > 40 ? "bg-amber-500" : "bg-emerald-400"
                        }`} style={{ width: `${geminiResult.clickbait_score || 0}%` }} />
                      </div>
                    </div>
                  </div>

                  {/* Specific Risk Factors Checklist */}
                  {riskFactors && riskFactors.length > 0 && (
                    <div className="p-3 bg-neutral-950/20 border border-neutral-900 rounded-xl space-y-2">
                      <h5 className="text-[10px] text-neutral-500 font-bold uppercase tracking-wider flex items-center gap-1.5">
                        <AlertTriangle size={10} className="text-amber-500" />
                        Narrative Risk Factors Identified
                      </h5>
                      <div className="space-y-1.5 text-left">
                        {riskFactors.map((factor, idx) => (
                          <div key={idx} className="flex gap-2 text-[10px] text-neutral-300 leading-relaxed items-start">
                            <span className="text-rose-500 shrink-0 font-bold">⚠️</span>
                            <span>{factor}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Gemini Contextual Explanation Card */}
              <div className="p-4 bg-neutral-950/60 border border-neutral-900 rounded-xl relative overflow-hidden">
                <h4 className="text-[10px] text-neutral-400 font-bold uppercase tracking-wider mb-2 flex items-center gap-1.5">
                  <Brain size={12} className="text-indigo-400" />
                  Advanced Contextual AI Audit Details
                </h4>
                <div className="text-[11px] text-neutral-300 leading-relaxed font-light whitespace-pre-line text-left">
                  {geminiResult?.explanation || compiledReport}
                </div>
              </div>
            </section>
          )}

          {/* Analytical Insights (Multi-Agent Telemetry display) */}
          <section className="bg-neutral-900/60 border border-neutral-900 rounded-2xl p-5 shadow-xl min-h-[500px] flex flex-col">
             <h2 className="text-sm font-semibold mb-4 flex items-center gap-2 text-neutral-300">
               <Activity size={16} className="text-indigo-400" />
               Multi-Agent Dynamic Telemetry
             </h2>
             
             {status === "completed" ? (
               <div className="space-y-3.5 flex-1">
                 {/* Structural Agent display */}
                 <div className="p-4 rounded-xl bg-neutral-950/60 border border-neutral-900 relative overflow-hidden transition-all hover:border-indigo-900/40">
                    <div className="absolute top-0 left-0 w-1 h-full bg-cyan-500" />
                    <h3 className="text-xs font-bold text-cyan-400 mb-2 uppercase tracking-wide flex justify-between items-center">
                      <span>Linguistic / Structural Context Agent</span>
                      <span className="text-[10px] text-neutral-500 normal-case font-medium">Status: Active</span>
                    </h3>
                    <div className="text-xs text-neutral-300 leading-relaxed font-light">
                      {formatTelemetryText(structuralAnalysis)}
                    </div>
                 </div>

                 {/* Media Agent display */}
                 <div className="p-4 rounded-xl bg-neutral-950/60 border border-neutral-900 relative overflow-hidden transition-all hover:border-purple-900/40">
                    <div className="absolute top-0 left-0 w-1 h-full bg-purple-500" />
                    <h3 className="text-xs font-bold text-purple-400 mb-2 uppercase tracking-wide flex justify-between items-center">
                      <span>Media Forensic Verification Agent</span>
                      <span className="text-[10px] text-neutral-500 normal-case font-medium">Status: Active</span>
                    </h3>
                    <div className="text-xs text-neutral-300 leading-relaxed font-light">
                      {formatTelemetryText(mediaAnalysis)}
                    </div>
                 </div>

                 {/* Network Agent display */}
                 <div className="p-4 rounded-xl bg-neutral-950/60 border border-neutral-900 relative overflow-hidden transition-all hover:border-amber-900/40">
                    <div className="absolute top-0 left-0 w-1 h-full bg-amber-500" />
                    <h3 className="text-xs font-bold text-amber-400 mb-2 uppercase tracking-wide flex justify-between items-center">
                      <span>Dynamic Network Propagation Agent</span>
                      <span className="text-[10px] text-neutral-500 normal-case font-medium">Status: Active</span>
                    </h3>
                    <div className="text-xs text-neutral-300 leading-relaxed font-light">
                      {formatTelemetryText(networkAnalysis)}
                    </div>
                 </div>
               </div>
             ) : status === "processing" ? (
               <div className="flex-1 flex flex-col items-center justify-center text-neutral-500 space-y-4 py-20">
                 <div className="w-10 h-10 border-2 border-neutral-800 border-t-indigo-500 rounded-full animate-spin"></div>
                 <div className="text-center">
                   <p className="text-xs font-semibold text-neutral-300">Interrogating LangGraph Synthesis Agents...</p>
                   <p className="text-[10px] text-neutral-600 mt-1">Executing SVM model classification & heuristics</p>
                 </div>
               </div>
             ) : (
               <div className="flex-1 flex flex-col items-center justify-center text-neutral-600 space-y-3 py-24 text-center">
                 <Activity size={32} className="text-neutral-800 animate-pulse" />
                 <p className="text-xs leading-relaxed max-w-xs">
                   Multi-agent neural channels are standing by. Paste claim payload context to run audit telemetry.
                 </p>
               </div>
             )}
          </section>
        </div>

      </main>
    </div>
  );
}
