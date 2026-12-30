export interface LegalSection {
  act: string;
  section: string;
  title: string;
  text: string;
  source_url: string;
}

// Public-domain Indian Bare Acts (summary/key statutory text references with official India Code links)
export const INDIAN_LEGAL_CORPUS: LegalSection[] = [
  {
    act: 'Negotiable Instruments Act, 1881',
    section: '138',
    title: 'Dishonour of cheque for insufficiency, etc., of funds in the account',
    text: 'Cheque dishonour becomes an offence if presented within validity period, payee sends a written demand notice within 30 days of receiving bank return memo, and drawer fails to make payment within 15 days of receipt of the notice.',
    source_url: 'https://www.indiacode.nic.in/handle/123456789/2189',
  },
  {
    act: 'Negotiable Instruments Act, 1881',
    section: '139',
    title: 'Presumption in favour of holder',
    text: 'It is presumed, unless the contrary is proved, that the holder of a cheque received the cheque for the discharge, in whole or in part, of any debt or other liability.',
    source_url: 'https://www.indiacode.nic.in/handle/123456789/2189',
  },
  {
    act: 'Negotiable Instruments Act, 1881',
    section: '141',
    title: 'Offences by companies',
    text: 'Where a Section 138 offence is committed by a company, every person in charge of and responsible for the conduct of business at the time of the offence, as well as the company, may be proceeded against unless due diligence or lack of knowledge is proved.',
    source_url: 'https://www.indiacode.nic.in/handle/123456789/2189',
  },
  {
    act: 'Negotiable Instruments Act, 1881',
    section: '142',
    title: 'Cognizance of offences',
    text: 'Complaint must be made in writing by the payee or holder in due course within one month of the date on which the cause of action arises under Section 138(c), before a Metropolitan Magistrate or Judicial Magistrate of the first class.',
    source_url: 'https://www.indiacode.nic.in/handle/123456789/2189',
  },
  {
    act: 'Consumer Protection Act, 2019',
    section: '2(7)',
    title: 'Definition of consumer',
    text: 'A consumer buys goods or hires services for consideration, including online/offline transactions, excluding purchases solely for resale or commercial purpose (subject to self-employment livelihood exception).',
    source_url: 'https://www.indiacode.nic.in/handle/123456789/15256',
  },
  {
    act: 'Consumer Protection Act, 2019',
    section: '34',
    title: 'Jurisdiction of District Commission',
    text: 'The District Consumer Disputes Redressal Commission entertains complaints where the value of goods or services paid as consideration falls within the notified pecuniary threshold and within territorial jurisdiction where the opposite party works or the consumer resides.',
    source_url: 'https://www.indiacode.nic.in/handle/123456789/15256',
  },
  {
    act: 'Consumer Protection Act, 2019',
    section: '35',
    title: 'Manner in which complaint shall be made',
    text: 'A complaint regarding defective goods or deficient services may be filed by the consumer, a recognised consumer association, or electronically in the prescribed manner before the District Commission.',
    source_url: 'https://www.indiacode.nic.in/handle/123456789/15256',
  },
  {
    act: 'Consumer Protection Act, 2019',
    section: '41',
    title: 'Appeal against order of District Commission',
    text: 'Any person aggrieved by an order of the District Commission may prefer an appeal to the State Commission within 45 days from the date of the order, subject to statutory pre-deposit conditions.',
    source_url: 'https://www.indiacode.nic.in/handle/123456789/15256',
  },
];

export interface SessionMemory {
  questions: string[];
  sections_read: string[];
  established_facts: string[];
}

export function searchLegalSections(query: string): LegalSection[] {
  const toks = (query.toLowerCase().match(/[a-z0-9]+/g) || []).filter((t) => t.length > 2);
  if (!toks.length) return [];
  return INDIAN_LEGAL_CORPUS
    .map((sec) => {
      const hay = `${sec.act} ${sec.section} ${sec.title} ${sec.text}`.toLowerCase();
      const score = toks.filter((t) => hay.includes(t)).length;
      return { sec, score };
    })
    .filter((x) => x.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, 3)
    .map((x) => x.sec);
}

export function lookupSectionByNumber(sectionNum: string): LegalSection | null {
  const target = sectionNum.trim().toLowerCase();
  return INDIAN_LEGAL_CORPUS.find((s) => s.section.toLowerCase() === target) ?? null;
}

export function runLegalResearchAgent(question: string, memory?: SessionMemory) {
  const mem: SessionMemory = {
    questions: [...(memory?.questions || [])],
    sections_read: [...(memory?.sections_read || [])],
    established_facts: [...(memory?.established_facts || [])],
  };
  mem.questions.push(question);

  // Planner: decompose into 2-3 sub-questions
  const secMatch = question.match(/section\s+([\d()a-z]+)/i);
  const subQuestions: string[] = [];
  if (secMatch) subQuestions.push(`Exact lookup for Section ${secMatch[1]}`);
  subQuestions.push(`Search statutory provisions relevant to: ${question}`);
  subQuestions.push(`Check related limitation, notice, or appeal procedure`);

  const toolCalls: Array<{ tool: string; arg: string; hits: number }> = [];
  const matchedSections = new Map<string, LegalSection>();

  if (secMatch) {
    const exact = lookupSectionByNumber(secMatch[1]);
    toolCalls.push({ tool: 'lookup_section', arg: secMatch[1], hits: exact ? 1 : 0 });
    if (exact) matchedSections.set(`${exact.act}:${exact.section}`, exact);
  }
  for (const hit of searchLegalSections(question)) {
    matchedSections.set(`${hit.act}:${hit.section}`, hit);
  }
  toolCalls.push({ tool: 'section_search', arg: question, hits: matchedSections.size });

  const hitsList = Array.from(matchedSections.values());
  for (const h of hitsList) {
    const label = `${h.act} §${h.section}`;
    if (!mem.sections_read.includes(label)) mem.sections_read.push(label);
    const fact = `${label}: ${h.title}`;
    if (!mem.established_facts.includes(fact)) mem.established_facts.push(fact);
  }

  const answer = hitsList.length
    ? hitsList.map((h) => `[${h.act}, Section ${h.section} — ${h.title}] ${h.text}`).join('\n\n')
    : 'Not found in the ingested Indian legal corpus (NI Act 1881 §§138, 139, 141, 142; Consumer Protection Act 2019 §§2(7), 34, 35, 41).';

  return {
    disclaimer: 'Educational demo, not legal advice.',
    plan: subQuestions,
    tool_calls: toolCalls,
    citations: hitsList.map((h) => ({
      act: h.act,
      section: h.section,
      title: h.title,
      source_url: h.source_url,
    })),
    answer,
    memory: mem,
  };
}
