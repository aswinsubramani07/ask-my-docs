import React, { useEffect, useState } from 'react'
import { Database, Zap, Shield, Activity, BookOpen, Menu, X, Upload } from 'lucide-react'
import ChatInterface from './components/ChatInterface'
import EvalDashboard from './components/EvalDashboard'
import FileUpload from './components/FileUpload'
import { useRAG } from './hooks/useRAG'

function StatusPill({ ok, label }) {
  return (
    <div className="flex items-center gap-2 text-xs">
      <div className={`w-2 h-2 rounded-full ${ok ? 'bg-emerald-400' : 'bg-red-400'}`} />
      <span className="text-gray-500">{label}</span>
    </div>
  )
}

export default function App() {
  const {
    messages, loading, health, uploadedFiles, indexReady,
    ask, checkHealth, clearMessages, fetchUploadedFiles,
    handleUploadComplete, handleClearUploads,
  } = useRAG()

  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [activeTab, setActiveTab] = useState('upload') // start on upload
  const [evalData, setEvalData] = useState(null)

  useEffect(() => {
    checkHealth()
    fetchUploadedFiles()
    const interval = setInterval(checkHealth, 30000)
    return () => clearInterval(interval)
  }, [checkHealth, fetchUploadedFiles])

  // Auto-switch to chat after upload
  useEffect(() => {
    if (indexReady && activeTab === 'upload' && uploadedFiles.length > 0) {
      // Small delay so user sees the success state
      const timer = setTimeout(() => setActiveTab('chat'), 1500)
      return () => clearTimeout(timer)
    }
  }, [indexReady, uploadedFiles, activeTab])

  return (
    <div className="h-screen flex bg-stone-50">
      {/* Sidebar */}
      <aside className={`
        fixed inset-y-0 left-0 z-40 w-72 bg-gray-900 text-white transform transition-transform duration-300 lg:relative lg:translate-x-0
        ${sidebarOpen ? 'translate-x-0' : '-translate-x-full'}
      `}>
        <div className="flex flex-col h-full">
          {/* Logo */}
          <div className="px-6 py-6 border-b border-white/10">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-3">
                <div className="w-9 h-9 rounded-lg bg-gradient-to-br from-amber-400 to-orange-500 flex items-center justify-center">
                  <BookOpen size={18} className="text-white" />
                </div>
                <div>
                  <h1 className="text-lg font-bold leading-tight">Ask My Docs</h1>
                  <p className="text-xs text-gray-400 mt-0.5">Production RAG</p>
                </div>
              </div>
              <button onClick={() => setSidebarOpen(false)} className="lg:hidden text-gray-400 hover:text-white">
                <X size={20} />
              </button>
            </div>
          </div>

          {/* Nav tabs */}
          <nav className="px-4 py-4 space-y-1">
            {[
              { id: 'upload', icon: Upload, label: 'Upload Docs' },
              { id: 'chat', icon: Zap, label: 'Ask Questions', disabled: !indexReady },
              { id: 'eval', icon: Activity, label: 'Eval Dashboard' },
            ].map(({ id, icon: Icon, label, disabled }) => (
              <button
                key={id}
                onClick={() => { if (!disabled) { setActiveTab(id); setSidebarOpen(false) } }}
                className={`w-full flex items-center gap-3 px-4 py-2.5 rounded-lg text-sm transition-colors ${
                  activeTab === id
                    ? 'bg-white/10 text-white'
                    : disabled
                    ? 'text-gray-600 cursor-not-allowed'
                    : 'text-gray-400 hover:text-white hover:bg-white/5'
                }`}
              >
                <Icon size={16} />
                {label}
                {id === 'chat' && !indexReady && (
                  <span className="ml-auto text-xs text-gray-600 bg-gray-800 px-2 py-0.5 rounded">
                    upload first
                  </span>
                )}
                {id === 'upload' && uploadedFiles.length > 0 && (
                  <span className="ml-auto text-xs text-amber-400 bg-amber-400/10 px-2 py-0.5 rounded">
                    {uploadedFiles.length}
                  </span>
                )}
              </button>
            ))}
          </nav>

          {/* Pipeline info */}
          <div className="px-6 py-4 mt-auto border-t border-white/10">
            <p className="text-xs text-gray-500 uppercase tracking-wider mb-3">Pipeline</p>
            <div className="space-y-3">
              <div className="flex items-center gap-2 text-xs text-gray-300">
                <Database size={12} className="text-amber-400" />
                <span>BM25 + FAISS Hybrid</span>
              </div>
              <div className="flex items-center gap-2 text-xs text-gray-300">
                <Zap size={12} className="text-violet-400" />
                <span>Cross-Encoder Reranking</span>
              </div>
              <div className="flex items-center gap-2 text-xs text-gray-300">
                <Shield size={12} className="text-emerald-400" />
                <span>Citation Enforcement</span>
              </div>
            </div>
          </div>

          {/* Health status */}
          <div className="px-6 py-4 border-t border-white/10">
            <p className="text-xs text-gray-500 uppercase tracking-wider mb-2">System</p>
            <div className="space-y-1.5">
              <StatusPill ok={health?.status === 'healthy'} label={`API: ${health?.status || '...'}`} />
              <StatusPill ok={health?.index_loaded} label={`Index: ${health?.total_chunks || 0} chunks`} />
            </div>
          </div>
        </div>
      </aside>

      {/* Overlay for mobile */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/40 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Main Content */}
      <main className="flex-1 flex flex-col min-w-0">
        {/* Top bar (mobile) */}
        <div className="lg:hidden flex items-center gap-3 px-4 py-3 border-b border-gray-200 bg-white">
          <button onClick={() => setSidebarOpen(true)} className="text-gray-600">
            <Menu size={20} />
          </button>
          <h1 className="text-lg font-bold text-gray-900">Ask My Docs</h1>
        </div>

        {/* Content */}
        <div className="flex-1 min-h-0">
          {activeTab === 'upload' ? (
            <div className="h-full overflow-y-auto">
              <div className="max-w-2xl mx-auto py-8 px-6">
                <div className="text-center mb-8">
                  <div className="w-16 h-16 rounded-2xl bg-gradient-to-br from-amber-400 to-orange-500 flex items-center justify-center mx-auto mb-4 shadow-lg">
                    <Upload size={28} className="text-white" />
                  </div>
                  <h2 className="text-2xl font-bold text-gray-900 mb-2">Upload your documents</h2>
                  <p className="text-gray-500 text-sm max-w-md mx-auto">
                    Upload .txt or .md files to build your knowledge base. Once indexed, you can ask questions and get cited answers.
                  </p>
                </div>

                <FileUpload
                  onUploadComplete={handleUploadComplete}
                  uploadedFiles={uploadedFiles}
                  onClear={handleClearUploads}
                />

                {indexReady && uploadedFiles.length > 0 && (
                  <div className="mt-6 text-center">
                    <button
                      onClick={() => setActiveTab('chat')}
                      className="inline-flex items-center gap-2 px-6 py-3 bg-gray-900 text-white rounded-xl hover:bg-gray-800 transition-colors shadow-sm text-sm font-medium"
                    >
                      <Zap size={16} />
                      Start asking questions
                    </button>
                  </div>
                )}
              </div>
            </div>
          ) : activeTab === 'chat' ? (
            <ChatInterface
              messages={messages}
              loading={loading}
              onSend={ask}
              onClear={clearMessages}
              indexReady={indexReady}
            />
          ) : (
            <div className="h-full overflow-y-auto">
              <div className="max-w-2xl mx-auto py-8 px-6">
                <h2 className="text-2xl font-bold text-gray-900 mb-2">Evaluation Dashboard</h2>
                <p className="text-sm text-gray-500 mb-6">
                  Quality metrics from the RAG evaluation pipeline. Scores must meet thresholds to pass the CI gate.
                </p>
                <div className="bg-white rounded-2xl border border-gray-200 shadow-sm">
                  <EvalDashboard evalData={evalData} />
                </div>
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  )
}