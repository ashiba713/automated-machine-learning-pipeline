import { useState, useEffect, useRef } from 'react';
import { motion, AnimatePresence, useInView } from 'framer-motion';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
  RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar,
} from 'recharts';
import {
  Database, Wand2, Code, GitBranch, Brain, Trophy, BarChart3, Shield,
  ChevronDown, Copy, Check, Folder, FileText, Terminal,
  BookOpen, Zap, Layers, ArrowRight, Star, Download,
  ExternalLink, Menu, X, Cpu, Eye, Activity, TrendingUp,
} from 'lucide-react';
import {
  pythonFiles, readmeContent, sampleOutput, modelComparisonData,
  confusionMatrices, folderStructure, features, installationSteps,
} from './data/projectData';

// ─── Syntax Highlighter ─────────────────────────────────────────
function highlightPython(code: string): string {
  let html = code
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/(".*?"|'.*?')/g, '<span class="syntax-string">$1</span>')
    .replace(/\b(def|class|import|from|return|if|else|elif|for|while|try|except|raise|with|as|pass|break|continue|lambda|yield|assert|del|global|nonlocal|and|or|not|in|is|None|True|False)\b/g, '<span class="syntax-keyword">$1</span>')
    .replace(/\b(print|len|range|enumerate|zip|map|filter|sorted|sum|min|max|abs|round|int|float|str|list|dict|tuple|set|open|input|type|isinstance|hasattr|getattr|setattr|super|self|cls)\b/g, '<span class="syntax-function">$1</span>')
    .replace(/\b(\d+\.?\d*)\b/g, '<span class="syntax-number">$1</span>')
    .replace(/(#.*$)/gm, '<span class="syntax-comment">$1</span>')
    .replace(/("""[\s\S]*?""")/g, '<span class="syntax-string">$1</span>')
    .replace(/("""[\s\S]*?""")/g, '<span class="syntax-string">$1</span>');
  return html;
}

// ─── Animated Section Wrapper ───────────────────────────────────
function AnimatedSection({ children, className = '', delay = 0 }: { children: React.ReactNode; className?: string; delay?: number }) {
  const ref = useRef(null);
  const isInView = useInView(ref, { once: true, margin: '-80px' });
  return (
    <motion.div
      ref={ref}
      initial={{ opacity: 0, y: 40 }}
      animate={isInView ? { opacity: 1, y: 0 } : {}}
      transition={{ duration: 0.7, delay, ease: 'easeOut' }}
      className={className}
    >
      {children}
    </motion.div>
  );
}

// ─── Navigation ─────────────────────────────────────────────────
function Navigation() {
  const [scrolled, setScrolled] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    const handleScroll = () => setScrolled(window.scrollY > 50);
    window.addEventListener('scroll', handleScroll);
    return () => window.removeEventListener('scroll', handleScroll);
  }, []);

  const navLinks = [
    { label: 'Overview', href: '#overview' },
    { label: 'Features', href: '#features' },
    { label: 'Structure', href: '#structure' },
    { label: 'Code', href: '#code' },
    { label: 'Results', href: '#results' },
    { label: 'Install', href: '#install' },
  ];

  return (
    <nav className={`fixed top-0 left-0 right-0 z-50 transition-all duration-300 ${scrolled ? 'glass py-3' : 'py-5 bg-transparent'}`}>
      <div className="max-w-7xl mx-auto px-6 flex items-center justify-between">
        <a href="#" className="flex items-center gap-2.5">
          <div className="w-9 h-9 rounded-lg bg-gradient-to-br from-primary-500 to-accent-500 flex items-center justify-center">
            <Brain className="w-5 h-5 text-white" />
          </div>
          <span className="text-lg font-bold text-white">ML<span className="text-primary-400">Classifier</span></span>
        </a>

        <div className="hidden md:flex items-center gap-1">
          {navLinks.map((link) => (
            <a
              key={link.href}
              href={link.href}
              className="px-4 py-2 text-sm text-dark-300 hover:text-white rounded-lg hover:bg-white/5 transition-colors"
            >
              {link.label}
            </a>
          ))}
        </div>

        <div className="hidden md:flex items-center gap-3">
          <a href="#code" className="flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-primary-600 hover:bg-primary-500 rounded-lg transition-colors">
            <Download className="w-4 h-4" />
            View Code
          </a>
        </div>

        <button onClick={() => setMobileOpen(!mobileOpen)} className="md:hidden text-white p-2">
          {mobileOpen ? <X className="w-6 h-6" /> : <Menu className="w-6 h-6" />}
        </button>
      </div>

      <AnimatePresence>
        {mobileOpen && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
            className="md:hidden glass border-t border-dark-700/50"
          >
            <div className="px-6 py-4 flex flex-col gap-1">
              {navLinks.map((link) => (
                <a
                  key={link.href}
                  href={link.href}
                  onClick={() => setMobileOpen(false)}
                  className="px-4 py-3 text-sm text-dark-300 hover:text-white rounded-lg hover:bg-white/5 transition-colors"
                >
                  {link.label}
                </a>
              ))}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </nav>
  );
}

// ─── Hero Section ───────────────────────────────────────────────
function HeroSection() {
  return (
    <section className="relative min-h-screen flex items-center justify-center hero-gradient overflow-hidden">
      {/* Background decorative elements */}
      <div className="absolute inset-0 overflow-hidden">
        <div className="absolute top-1/4 left-1/4 w-96 h-96 bg-primary-500/10 rounded-full blur-3xl" />
        <div className="absolute bottom-1/4 right-1/4 w-80 h-80 bg-accent-500/10 rounded-full blur-3xl" />
        <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[600px] h-[600px] bg-primary-600/5 rounded-full blur-3xl" />
      </div>

      <div className="relative z-10 max-w-5xl mx-auto px-6 text-center pt-20">
        <motion.div
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8 }}
        >
          <div className="inline-flex items-center gap-2 px-4 py-2 rounded-full bg-primary-500/10 border border-primary-500/20 text-primary-300 text-sm mb-8">
            <Zap className="w-4 h-4" />
            Production-Ready ML Pipeline
          </div>
        </motion.div>

        <motion.h1
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8, delay: 0.1 }}
          className="text-5xl md:text-7xl font-bold text-white leading-tight mb-6"
        >
          Automated ML
          <br />
          <span className="gradient-text">Classification</span> Pipeline
        </motion.h1>

        <motion.p
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8, delay: 0.2 }}
          className="text-lg md:text-xl text-dark-400 max-w-2xl mx-auto mb-10"
        >
          A complete, GitHub-ready machine learning project that works with
          <span className="text-white font-medium"> ANY labeled CSV dataset</span>.
          Automatically preprocesses, trains 5 algorithms, and selects the best model.
        </motion.p>

        <motion.div
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8, delay: 0.3 }}
          className="flex flex-col sm:flex-row items-center justify-center gap-4 mb-16"
        >
          <a
            href="#code"
            className="flex items-center gap-2 px-8 py-4 bg-gradient-to-r from-primary-600 to-primary-500 hover:from-primary-500 hover:to-primary-400 text-white font-semibold rounded-xl transition-all shadow-lg shadow-primary-500/25"
          >
            <Eye className="w-5 h-5" />
            Explore the Code
          </a>
          <a
            href="#install"
            className="flex items-center gap-2 px-8 py-4 bg-dark-800 hover:bg-dark-700 text-white font-semibold rounded-xl border border-dark-600 transition-all"
          >
            <Terminal className="w-5 h-5" />
            Installation Guide
          </a>
        </motion.div>

        {/* Stats */}
        <motion.div
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8, delay: 0.5 }}
          className="grid grid-cols-2 md:grid-cols-4 gap-4 max-w-3xl mx-auto"
        >
          {[
            { icon: Brain, label: 'ML Algorithms', value: '5' },
            { icon: FileText, label: 'Python Files', value: '6' },
            { icon: BarChart3, label: 'Visualizations', value: '4' },
            { icon: Star, label: 'Metrics Tracked', value: '5' },
          ].map((stat, i) => (
            <div key={i} className="glass rounded-xl p-4 text-center">
              <stat.icon className="w-6 h-6 text-primary-400 mx-auto mb-2" />
              <div className="text-2xl font-bold text-white">{stat.value}</div>
              <div className="text-xs text-dark-400">{stat.label}</div>
            </div>
          ))}
        </motion.div>
      </div>

      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 1.2 }}
        className="absolute bottom-8 left-1/2 -translate-x-1/2"
      >
        <a href="#overview" className="flex flex-col items-center gap-2 text-dark-400 hover:text-primary-400 transition-colors">
          <span className="text-xs">Scroll to explore</span>
          <ChevronDown className="w-5 h-5 animate-bounce" />
        </a>
      </motion.div>
    </section>
  );
}

// ─── Overview Section ───────────────────────────────────────────
function OverviewSection() {
  return (
    <section id="overview" className="py-24 px-6">
      <div className="max-w-6xl mx-auto">
        <AnimatedSection>
          <div className="text-center mb-16">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-accent-500/10 border border-accent-500/20 text-accent-300 text-xs font-medium mb-4">
              <Layers className="w-3.5 h-3.5" />
              Pipeline Overview
            </div>
            <h2 className="text-3xl md:text-4xl font-bold text-white mb-4">
              How It Works
            </h2>
            <p className="text-dark-400 max-w-xl mx-auto">
              The pipeline follows a 6-step process from raw data to trained model,
              completely automated and configurable.
            </p>
          </div>
        </AnimatedSection>

        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
          {[
            { step: '01', title: 'Load CSV', desc: 'Reads any CSV file with automatic type detection', icon: Database, color: 'from-blue-500 to-cyan-500' },
            { step: '02', title: 'Clean Data', desc: 'Handles missing values with smart imputation', icon: Wand2, color: 'from-emerald-500 to-teal-500' },
            { step: '03', title: 'Engineer Features', desc: 'Creates ratio features for correlated pairs', icon: GitBranch, color: 'from-violet-500 to-purple-500' },
            { step: '04', title: 'Encode & Scale', desc: 'One-Hot encoding + StandardScaler normalization', icon: Code, color: 'from-amber-500 to-orange-500' },
            { step: '05', title: 'Train Models', desc: 'Trains 5 algorithms with optimized defaults', icon: Cpu, color: 'from-rose-500 to-pink-500' },
            { step: '06', title: 'Compare & Select', desc: 'Auto-selects best model based on F1 score', icon: Trophy, color: 'from-primary-500 to-accent-500' },
          ].map((item, i) => (
            <AnimatedSection key={i} delay={i * 0.1}>
              <div className="glass rounded-xl p-6 hover:border-primary-500/30 transition-all group">
                <div className="flex items-start justify-between mb-4">
                  <div className={`w-10 h-10 rounded-lg bg-gradient-to-br ${item.color} flex items-center justify-center`}>
                    <item.icon className="w-5 h-5 text-white" />
                  </div>
                  <span className="text-3xl font-bold text-dark-700 group-hover:text-primary-500/30 transition-colors">{item.step}</span>
                </div>
                <h3 className="text-lg font-semibold text-white mb-2">{item.title}</h3>
                <p className="text-sm text-dark-400">{item.desc}</p>
              </div>
            </AnimatedSection>
          ))}
        </div>
      </div>
    </section>
  );
}

// ─── Features Section ───────────────────────────────────────────
function FeaturesSection() {
  const iconMap: Record<string, React.ElementType> = {
    Database, Wand2, Code, GitBranch, Brain, Trophy, BarChart3, Shield,
  };

  return (
    <section id="features" className="py-24 px-6 bg-dark-950/50">
      <div className="max-w-6xl mx-auto">
        <AnimatedSection>
          <div className="text-center mb-16">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-primary-500/10 border border-primary-500/20 text-primary-300 text-xs font-medium mb-4">
              <Star className="w-3.5 h-3.5" />
              Capabilities
            </div>
            <h2 className="text-3xl md:text-4xl font-bold text-white mb-4">
              Key Features
            </h2>
            <p className="text-dark-400 max-w-xl mx-auto">
              Built with production-quality standards, designed for real-world datasets.
            </p>
          </div>
        </AnimatedSection>

        <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-5">
          {features.map((feat, i) => {
            const Icon = iconMap[feat.icon] || Star;
            return (
              <AnimatedSection key={i} delay={i * 0.08}>
                <div className="glass rounded-xl p-5 h-full hover:bg-dark-800/50 transition-all group">
                  <div className="w-10 h-10 rounded-lg bg-primary-500/10 flex items-center justify-center mb-4 group-hover:bg-primary-500/20 transition-colors">
                    <Icon className="w-5 h-5 text-primary-400" />
                  </div>
                  <h3 className="text-sm font-semibold text-white mb-2">{feat.title}</h3>
                  <p className="text-xs text-dark-400 leading-relaxed">{feat.description}</p>
                </div>
              </AnimatedSection>
            );
          })}
        </div>
      </div>
    </section>
  );
}

// ─── Folder Structure Section ───────────────────────────────────
function FolderStructureSection() {
  const [expanded, setExpanded] = useState<Set<string>>(new Set(['ml-classifier/', 'outputs/', 'data/']));

  const toggle = (name: string) => {
    const next = new Set(expanded);
    if (next.has(name)) next.delete(name);
    else next.add(name);
    setExpanded(next);
  };

  interface Node {
    name: string;
    type: string;
    description: string;
    size?: string;
    children?: Node[];
  }

  const renderNode = (node: Node, depth = 0) => {
    const isFolder = node.type === 'folder';
    const isExpanded = expanded.has(node.name);
    const hasChildren = node.children && node.children.length > 0;

    return (
      <div key={node.name}>
        <div
          className="flex items-center gap-2 py-1.5 px-2 rounded-lg hover:bg-white/5 cursor-pointer transition-colors"
          style={{ paddingLeft: `${depth * 20 + 8}px` }}
          onClick={() => isFolder && hasChildren && toggle(node.name)}
        >
          {isFolder ? (
            <>
              <ChevronDown className={`w-3.5 h-3.5 text-dark-500 transition-transform ${isExpanded ? '' : '-rotate-90'}`} />
              <Folder className="w-4 h-4 text-amber-400" />
            </>
          ) : (
            <>
              <span className="w-3.5" />
              <FileText className="w-4 h-4 text-primary-400" />
            </>
          )}
          <span className="text-sm text-dark-200 font-mono">{node.name.replace('/', '')}</span>
          {node.size && <span className="text-xs text-dark-600 ml-auto">{node.size}</span>}
        </div>
        {isFolder && isExpanded && hasChildren && (
          <div>
            {node.children!.map((child) => renderNode(child, depth + 1))}
          </div>
        )}
      </div>
    );
  };

  return (
    <section id="structure" className="py-24 px-6">
      <div className="max-w-6xl mx-auto">
        <AnimatedSection>
          <div className="text-center mb-16">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-emerald-500/10 border border-emerald-500/20 text-emerald-300 text-xs font-medium mb-4">
              <Folder className="w-3.5 h-3.5" />
              Project Structure
            </div>
            <h2 className="text-3xl md:text-4xl font-bold text-white mb-4">
              Clean Architecture
            </h2>
            <p className="text-dark-400 max-w-xl mx-auto">
              Modular design with clear separation of concerns. Each file has a single responsibility.
            </p>
          </div>
        </AnimatedSection>

        <div className="grid lg:grid-cols-2 gap-8">
          <AnimatedSection delay={0.1}>
            <div className="glass rounded-xl p-4 glow-border">
              <div className="flex items-center gap-2 mb-4 pb-3 border-b border-dark-700/50">
                <Folder className="w-4 h-4 text-amber-400" />
                <span className="text-sm font-medium text-dark-300">File Explorer</span>
              </div>
              <div className="code-font text-sm">
                {folderStructure.map((node) => renderNode(node))}
              </div>
            </div>
          </AnimatedSection>

          <AnimatedSection delay={0.2}>
            <div className="space-y-4">
              {[
                { file: 'main.py', desc: 'Orchestrates the entire pipeline. Parses CLI arguments, calls preprocessing, trains models, generates visualizations, and saves results.', lines: 180 },
                { file: 'preprocessing.py', desc: 'Handles all data preparation: loading CSV, missing value imputation, automatic encoding, feature scaling, and stratified train/test split.', lines: 220 },
                { file: 'model.py', desc: 'Defines the ModelTrainer class. Initializes 5 algorithms, trains each one, calculates metrics, and automatically selects the best model.', lines: 190 },
                { file: 'visualization.py', desc: 'Generates publication-quality plots: model comparison bars, confusion matrix grids, feature importance charts, and ROC curves.', lines: 200 },
                { file: 'utils.py', desc: 'Utility functions: logger setup, execution timer decorator, dataframe validation, and result saving helpers.', lines: 85 },
              ].map((item, i) => (
                <div key={i} className="glass rounded-xl p-5 hover:border-primary-500/20 transition-all">
                  <div className="flex items-center justify-between mb-2">
                    <div className="flex items-center gap-2">
                      <FileText className="w-4 h-4 text-primary-400" />
                      <span className="text-sm font-mono font-semibold text-white">{item.file}</span>
                    </div>
                    <span className="text-xs text-dark-500 font-mono">{item.lines} lines</span>
                  </div>
                  <p className="text-xs text-dark-400 leading-relaxed">{item.desc}</p>
                </div>
              ))}
            </div>
          </AnimatedSection>
        </div>
      </div>
    </section>
  );
}

// ─── Code Explorer Section ──────────────────────────────────────
function CodeExplorerSection() {
  const [activeFile, setActiveFile] = useState('main.py');
  const [copied, setCopied] = useState(false);

  const fileTabs = Object.keys(pythonFiles);

  const handleCopy = () => {
    navigator.clipboard.writeText(pythonFiles[activeFile].code);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <section id="code" className="py-24 px-6 bg-dark-950/50">
      <div className="max-w-6xl mx-auto">
        <AnimatedSection>
          <div className="text-center mb-16">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-violet-500/10 border border-violet-500/20 text-violet-300 text-xs font-medium mb-4">
              <Code className="w-3.5 h-3.5" />
              Source Code
            </div>
            <h2 className="text-3xl md:text-4xl font-bold text-white mb-4">
              Production-Quality Code
            </h2>
            <p className="text-dark-400 max-w-xl mx-auto">
              Fully documented, type-hinted, and error-handled. Beginner-friendly with professional standards.
            </p>
          </div>
        </AnimatedSection>

        <AnimatedSection delay={0.1}>
          <div className="glass rounded-xl overflow-hidden glow-border">
            {/* Tab bar */}
            <div className="flex items-center gap-1 px-2 pt-2 pb-0 border-b border-dark-700/50 overflow-x-auto">
              {fileTabs.map((file) => (
                <button
                  key={file}
                  onClick={() => setActiveFile(file)}
                  className={`flex items-center gap-2 px-4 py-2.5 text-sm font-mono rounded-t-lg transition-all whitespace-nowrap ${
                    activeFile === file
                      ? 'bg-dark-800 text-white border-t border-x border-dark-600'
                      : 'text-dark-400 hover:text-dark-200 hover:bg-dark-800/50'
                  }`}
                >
                  <FileText className="w-3.5 h-3.5" />
                  {file}
                </button>
              ))}
              <div className="flex-1" />
              <button
                onClick={handleCopy}
                className="flex items-center gap-1.5 px-3 py-2 text-xs text-dark-400 hover:text-white transition-colors"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                {copied ? 'Copied!' : 'Copy'}
              </button>
            </div>

            {/* Code content */}
            <div className="overflow-x-auto">
              <pre className="code-font text-sm p-6 leading-relaxed" style={{ counterReset: 'line' }}>
                <code
                  dangerouslySetInnerHTML={{
                    __html: pythonFiles[activeFile].code
                      .split('\n')
                      .map((line) => `<div class="code-line">${highlightPython(line) || '&nbsp;'}</div>`)
                      .join(''),
                  }}
                />
              </pre>
            </div>
          </div>
        </AnimatedSection>
      </div>
    </section>
  );
}

// ─── Results Section ────────────────────────────────────────────
function ResultsSection() {
  const [activeTab, setActiveTab] = useState<'chart' | 'radar' | 'matrix' | 'output'>('chart');

  return (
    <section id="results" className="py-24 px-6">
      <div className="max-w-6xl mx-auto">
        <AnimatedSection>
          <div className="text-center mb-16">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-rose-500/10 border border-rose-500/20 text-rose-300 text-xs font-medium mb-4">
              <Activity className="w-3.5 h-3.5" />
              Sample Results
            </div>
            <h2 className="text-3xl md:text-4xl font-bold text-white mb-4">
              Model Comparison
            </h2>
            <p className="text-dark-400 max-w-xl mx-auto">
              Interactive visualization of algorithm performance on the Iris dataset.
            </p>
          </div>
        </AnimatedSection>

        {/* Tab buttons */}
        <AnimatedSection delay={0.1}>
          <div className="flex items-center gap-2 mb-8 overflow-x-auto pb-2">
            {[
              { id: 'chart' as const, label: 'Bar Chart', icon: BarChart3 },
              { id: 'radar' as const, label: 'Radar Chart', icon: Activity },
              { id: 'matrix' as const, label: 'Confusion Matrix', icon: Grid3X3 },
              { id: 'output' as const, label: 'Terminal Output', icon: Terminal },
            ].map((tab) => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`flex items-center gap-2 px-4 py-2.5 rounded-lg text-sm font-medium transition-all whitespace-nowrap ${
                  activeTab === tab.id
                    ? 'bg-primary-600 text-white'
                    : 'bg-dark-800 text-dark-400 hover:text-white hover:bg-dark-700'
                }`}
              >
                <tab.icon className="w-4 h-4" />
                {tab.label}
              </button>
            ))}
          </div>
        </AnimatedSection>

        <AnimatePresence mode="wait">
          {activeTab === 'chart' && (
            <motion.div
              key="chart"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              transition={{ duration: 0.3 }}
            >
              <div className="glass rounded-xl p-6 glow-border">
                <h3 className="text-lg font-semibold text-white mb-6">Performance Metrics Comparison</h3>
                <ResponsiveContainer width="100%" height={400}>
                  <BarChart data={modelComparisonData} margin={{ top: 20, right: 30, left: 0, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="model" tick={{ fill: '#94a3b8', fontSize: 12 }} />
                    <YAxis tick={{ fill: '#94a3b8', fontSize: 12 }} domain={[0.85, 1]} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '8px' }}
                      labelStyle={{ color: '#f1f5f9' }}
                      itemStyle={{ color: '#e2e8f0' }}
                    />
                    <Legend wrapperStyle={{ color: '#94a3b8' }} />
                    <Bar dataKey="accuracy" fill="#0ea5e9" radius={[4, 4, 0, 0]} name="Accuracy" />
                    <Bar dataKey="precision" fill="#22c55e" radius={[4, 4, 0, 0]} name="Precision" />
                    <Bar dataKey="recall" fill="#f59e0b" radius={[4, 4, 0, 0]} name="Recall" />
                    <Bar dataKey="f1" fill="#ef4444" radius={[4, 4, 0, 0]} name="F1 Score" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </motion.div>
          )}

          {activeTab === 'radar' && (
            <motion.div
              key="radar"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              transition={{ duration: 0.3 }}
            >
              <div className="glass rounded-xl p-6 glow-border">
                <h3 className="text-lg font-semibold text-white mb-6">Multi-Metric Radar View</h3>
                <ResponsiveContainer width="100%" height={450}>
                  <RadarChart cx="50%" cy="50%" outerRadius="70%" data={modelComparisonData}>
                    <PolarGrid stroke="#334155" />
                    <PolarAngleAxis dataKey="model" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                    <PolarRadiusAxis angle={90} domain={[0.85, 1]} tick={{ fill: '#64748b', fontSize: 10 }} />
                    <Radar name="Accuracy" dataKey="accuracy" stroke="#0ea5e9" fill="#0ea5e9" fillOpacity={0.15} strokeWidth={2} />
                    <Radar name="Precision" dataKey="precision" stroke="#22c55e" fill="#22c55e" fillOpacity={0.15} strokeWidth={2} />
                    <Radar name="Recall" dataKey="recall" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.15} strokeWidth={2} />
                    <Radar name="F1 Score" dataKey="f1" stroke="#ef4444" fill="#ef4444" fillOpacity={0.15} strokeWidth={2} />
                    <Legend wrapperStyle={{ color: '#94a3b8' }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '8px' }}
                    />
                  </RadarChart>
                </ResponsiveContainer>
              </div>
            </motion.div>
          )}

          {activeTab === 'matrix' && (
            <motion.div
              key="matrix"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              transition={{ duration: 0.3 }}
            >
              <div className="grid md:grid-cols-3 gap-6">
                {confusionMatrices.map((cm, i) => (
                  <div key={i} className="glass rounded-xl p-5 glow-border">
                    <h4 className="text-sm font-semibold text-white mb-4 text-center">{cm.model}</h4>
                    <div className="overflow-x-auto">
                      <table className="w-full text-center">
                        <thead>
                          <tr>
                            <th className="p-2 text-xs text-dark-500"></th>
                            {cm.classes.map((c) => (
                              <th key={c} className="p-2 text-xs text-dark-400 font-mono">{c.slice(0, 3)}</th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {cm.matrix.map((row, ri) => (
                            <tr key={ri}>
                              <td className="p-2 text-xs text-dark-400 font-mono">{cm.classes[ri].slice(0, 3)}</td>
                              {row.map((val, ci) => {
                                const maxVal = Math.max(...cm.matrix.flat());
                                const intensity = val / maxVal;
                                return (
                                  <td
                                    key={ci}
                                    className="p-3 text-sm font-mono font-semibold rounded"
                                    style={{
                                      backgroundColor: ri === ci
                                        ? `rgba(34, 197, 94, ${0.1 + intensity * 0.4})`
                                        : `rgba(239, 68, 68, ${0.1 + intensity * 0.3})`,
                                      color: ri === ci ? '#4ade80' : '#f87171',
                                    }}
                                  >
                                    {val}
                                  </td>
                                );
                              })}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                    <div className="flex items-center justify-center gap-4 mt-3 text-xs text-dark-500">
                      <span className="flex items-center gap-1"><span className="w-2 h-2 rounded bg-emerald-500/30" /> Correct</span>
                      <span className="flex items-center gap-1"><span className="w-2 h-2 rounded bg-red-500/20" /> Incorrect</span>
                    </div>
                  </div>
                ))}
              </div>
            </motion.div>
          )}

          {activeTab === 'output' && (
            <motion.div
              key="output"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              transition={{ duration: 0.3 }}
            >
              <div className="glass rounded-xl overflow-hidden glow-border">
                <div className="flex items-center gap-2 px-4 py-3 border-b border-dark-700/50 bg-dark-900/50">
                  <Terminal className="w-4 h-4 text-emerald-400" />
                  <span className="text-sm font-medium text-dark-300">Terminal Output</span>
                  <span className="text-xs text-dark-600 ml-auto font-mono">main.py --data iris.csv --target species</span>
                </div>
                <pre className="code-font text-xs p-6 leading-relaxed overflow-x-auto text-dark-300">
                  {sampleOutput}
                </pre>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </section>
  );
}

// ─── Installation Section ───────────────────────────────────────
function InstallationSection() {
  const [copiedStep, setCopiedStep] = useState<number | null>(null);

  const handleCopyStep = (step: number, command: string) => {
    navigator.clipboard.writeText(command);
    setCopiedStep(step);
    setTimeout(() => setCopiedStep(null), 2000);
  };

  return (
    <section id="install" className="py-24 px-6 bg-dark-950/50">
      <div className="max-w-6xl mx-auto">
        <AnimatedSection>
          <div className="text-center mb-16">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-500/10 border border-cyan-500/20 text-cyan-300 text-xs font-medium mb-4">
              <Download className="w-3.5 h-3.5" />
              Get Started
            </div>
            <h2 className="text-3xl md:text-4xl font-bold text-white mb-4">
              Installation Guide
            </h2>
            <p className="text-dark-400 max-w-xl mx-auto">
              Get up and running in under 5 minutes with these simple steps.
            </p>
          </div>
        </AnimatedSection>

        <div className="grid lg:grid-cols-2 gap-8">
          {/* Steps */}
          <div className="space-y-4">
            {installationSteps.map((step, i) => (
              <AnimatedSection key={i} delay={i * 0.1}>
                <div className="glass rounded-xl p-5 hover:border-primary-500/20 transition-all">
                  <div className="flex items-start gap-4">
                    <div className="w-8 h-8 rounded-lg bg-primary-500/10 flex items-center justify-center flex-shrink-0 mt-0.5">
                      <span className="text-sm font-bold text-primary-400">{step.step}</span>
                    </div>
                    <div className="flex-1 min-w-0">
                      <h3 className="text-sm font-semibold text-white mb-1">{step.title}</h3>
                      <p className="text-xs text-dark-400 mb-3">{step.description}</p>
                      <div className="relative">
                        <pre className="code-font text-xs bg-dark-900 rounded-lg p-3 text-dark-300 overflow-x-auto border border-dark-700/50">
                          {step.command}
                        </pre>
                        <button
                          onClick={() => handleCopyStep(step.step, step.command)}
                          className="absolute top-2 right-2 p-1.5 rounded-md bg-dark-800 hover:bg-dark-700 transition-colors"
                        >
                          {copiedStep === step.step ? (
                            <Check className="w-3.5 h-3.5 text-emerald-400" />
                          ) : (
                            <Copy className="w-3.5 h-3.5 text-dark-500" />
                          )}
                        </button>
                      </div>
                    </div>
                  </div>
                </div>
              </AnimatedSection>
            ))}
          </div>

          {/* Requirements & README preview */}
          <div className="space-y-6">
            <AnimatedSection delay={0.2}>
              <div className="glass rounded-xl p-5 glow-border">
                <div className="flex items-center gap-2 mb-4">
                  <FileText className="w-4 h-4 text-primary-400" />
                  <h3 className="text-sm font-semibold text-white">requirements.txt</h3>
                </div>
                <pre className="code-font text-xs bg-dark-900 rounded-lg p-4 text-dark-300 border border-dark-700/50">
                  {pythonFiles['requirements.txt'].code}
                </pre>
              </div>
            </AnimatedSection>

            <AnimatedSection delay={0.3}>
              <div className="glass rounded-xl p-5 glow-border">
                <div className="flex items-center gap-2 mb-4">
                  <BookOpen className="w-4 h-4 text-accent-400" />
                  <h3 className="text-sm font-semibold text-white">README.md Preview</h3>
                </div>
                <div className="bg-dark-900 rounded-lg p-4 border border-dark-700/50 max-h-64 overflow-y-auto">
                  <pre className="text-xs text-dark-300 leading-relaxed whitespace-pre-wrap">
                    {readmeContent.slice(0, 1200)}...
                  </pre>
                </div>
                <a
                  href="#"
                  onClick={(e) => {
                    e.preventDefault();
                    const el = document.getElementById('code');
                    el?.scrollIntoView({ behavior: 'smooth' });
                  }}
                  className="flex items-center gap-1.5 mt-3 text-xs text-primary-400 hover:text-primary-300 transition-colors"
                >
                  View full README in Code Explorer
                  <ArrowRight className="w-3 h-3" />
                </a>
              </div>
            </AnimatedSection>

            <AnimatedSection delay={0.4}>
              <div className="glass rounded-xl p-5">
                <div className="flex items-center gap-2 mb-4">
                  <TrendingUp className="w-4 h-4 text-emerald-400" />
                  <h3 className="text-sm font-semibold text-white">Future Improvements</h3>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  {[
                    'Hyperparameter tuning (GridSearchCV)',
                    'Cross-validation support',
                    'Neural network (MLP)',
                    'XGBoost & LightGBM',
                    'Feature selection (RFE)',
                    'Model serialization',
                    'Streamlit web UI',
                    'Docker containerization',
                    'MLflow tracking',
                    'SHAP explanations',
                  ].map((item, i) => (
                    <div key={i} className="flex items-center gap-2 text-xs text-dark-400">
                      <div className="w-1.5 h-1.5 rounded-full bg-emerald-500/50 flex-shrink-0" />
                      {item}
                    </div>
                  ))}
                </div>
              </div>
            </AnimatedSection>
          </div>
        </div>
      </div>
    </section>
  );
}

// ─── Footer ─────────────────────────────────────────────────────
function Footer() {
  return (
    <footer className="py-16 px-6 border-t border-dark-800">
      <div className="max-w-6xl mx-auto">
        <div className="grid md:grid-cols-3 gap-10 mb-12">
          <div>
            <div className="flex items-center gap-2.5 mb-4">
              <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-primary-500 to-accent-500 flex items-center justify-center">
                <Brain className="w-4 h-4 text-white" />
              </div>
              <span className="text-base font-bold text-white">ML<span className="text-primary-400">Classifier</span></span>
            </div>
            <p className="text-sm text-dark-400 leading-relaxed">
              A production-ready machine learning classification pipeline designed
              for real-world datasets. Built with Python, scikit-learn, and love.
            </p>
          </div>

          <div>
            <h4 className="text-sm font-semibold text-white mb-4">Quick Links</h4>
            <div className="space-y-2">
              {[
                { label: 'Overview', href: '#overview' },
                { label: 'Features', href: '#features' },
                { label: 'Source Code', href: '#code' },
                { label: 'Installation', href: '#install' },
              ].map((link) => (
                <a key={link.href} href={link.href} className="block text-sm text-dark-400 hover:text-primary-400 transition-colors">
                  {link.label}
                </a>
              ))}
            </div>
          </div>

          <div>
            <h4 className="text-sm font-semibold text-white mb-4">Technologies</h4>
            <div className="flex flex-wrap gap-2">
              {['Python', 'pandas', 'numpy', 'scikit-learn', 'matplotlib', 'seaborn'].map((tech) => (
                <span key={tech} className="px-3 py-1 text-xs text-dark-300 bg-dark-800 rounded-full border border-dark-700/50">
                  {tech}
                </span>
              ))}
            </div>
          </div>
        </div>

        <div className="pt-8 border-t border-dark-800 flex flex-col md:flex-row items-center justify-between gap-4">
          <p className="text-xs text-dark-500">
            ML Classification Pipeline v1.0.0 — Built for educational and production use.
          </p>
          <div className="flex items-center gap-4">
            <a href="#" className="text-dark-500 hover:text-primary-400 transition-colors">
              <svg className="w-4 h-4" viewBox="0 0 24 24" fill="currentColor"><path d="M12 0c-6.626 0-12 5.373-12 12 0 5.302 3.438 9.8 8.207 11.387.599.111.793-.261.793-.577v-2.234c-3.338.726-4.033-1.416-4.033-1.416-.546-1.387-1.333-1.756-1.333-1.756-1.089-.745.083-.729.083-.729 1.205.084 1.839 1.237 1.839 1.237 1.07 1.834 2.807 1.304 3.492.997.107-.775.418-1.305.762-1.604-2.665-.305-5.467-1.334-5.467-5.931 0-1.311.469-2.381 1.236-3.221-.124-.303-.535-1.524.117-3.176 0 0 1.008-.322 3.301 1.23.957-.266 1.983-.399 3.003-.404 1.02.005 2.047.138 3.006.404 2.291-1.552 3.297-1.23 3.297-1.23.653 1.653.242 2.874.118 3.176.77.84 1.235 1.911 1.235 3.221 0 4.609-2.807 5.624-5.479 5.921.43.372.823 1.102.823 2.222v3.293c0 .319.192.694.801.576 4.765-1.589 8.199-6.086 8.199-11.386 0-6.627-5.373-12-12-12z"/></svg>
            </a>
            <a href="#" className="text-dark-500 hover:text-primary-400 transition-colors">
              <ExternalLink className="w-4 h-4" />
            </a>
          </div>
        </div>
      </div>
    </footer>
  );
}

// Missing import
function Grid3X3(props: React.SVGProps<SVGSVGElement>) {
  return (
    <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" {...props}>
      <rect width="18" height="18" x="3" y="3" rx="2" />
      <path d="M3 9h18" />
      <path d="M3 15h18" />
      <path d="M9 3v18" />
      <path d="M15 3v18" />
    </svg>
  );
}

// ─── Main App ───────────────────────────────────────────────────
export default function App() {
  return (
    <div className="min-h-screen bg-dark-950 text-dark-100">
      <Navigation />
      <HeroSection />
      <OverviewSection />
      <FeaturesSection />
      <FolderStructureSection />
      <CodeExplorerSection />
      <ResultsSection />
      <InstallationSection />
      <Footer />
    </div>
  );
}
