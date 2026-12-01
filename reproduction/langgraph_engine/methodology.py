"""Role-specific fidelity and mechanically grounded paper evidence.

Reference acceptance means faithful to the supplied author repository under the
shared experimental controls. It does not assert that the repository exactly
matches every statement in the paper. Paper-only fidelity is reviewed separately.
"""
import re
import unicodedata

BRANCH_ROLES = {
    'author': {
        'role': 'author_reference',
        'requirements': (
            'Preserve the actual author model computations and method-specific defaults. '
            'Apply shared protocol controls for data, dimensions, optimization, selection and seeds. '
            'Do not rewrite architecture, tensor indexing, normalization or mathematical operations '
            'just to match a paper interpretation or an independent implementation assumption. '
            'Use real source for the requested method; an unrelated model or invented reference is unacceptable. '
            'Record paper-versus-author differences with evidence as paper_discrepancies. These are '
            'qualitative findings, not reasons to reject an otherwise faithful executable reference. '
            'Reject changed author computations, shared-control violations, missing assets or wrong methods.'),
    },
    'generated': {
        'role': 'paper_only',
        'requirements': (
            'Implement directly supported paper requirements and document derived assumptions. '
            'Do not access author source, author reviews, reference-specific findings or results. '
            'Paper choices apply to this branch; shared experimental controls apply to both branches. '
            'A discrepancy in the author reference does not authorize changing this implementation.'),
    },
}


def review_requirements(branch, stage):
    if stage == 'implementation':
        return BRANCH_ROLES[branch]['requirements']
    if stage == 'training':
        return (
            'TRAINING EXECUTION REVIEW of the already approved '+BRANCH_ROLES[branch]['role']+'. '
            'Use source-approval.json to bind the implementation review, source inventory and lock '
            'to the source files actually trained in every seed folder. Inspect stdout, checkpoint '
            'metadata, selection and common protocol controls. Reference/paper source fidelity was '
            'reviewed in the preceding stage; do not require that review to be repeated or demand '
            'paper conformity from an author reference. Changed locked files or inconsistent execution '
            'records remain blocking. The author repository and adaptation record are supplied to '
            'the author reviewer only if a provenance check needs them. No test data is available.')
    return ''


def normalized_text(value):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', value).replace('\u00ad', '').translate(str.maketrans({'’': "'", '‘': "'", '“': '"', '”': '"'}))).strip()


def quote_matches(quote, page):
    # PDF layout can split a word over two physical lines. Only join an actual
    # line-end hyphen, never remove ordinary in-line hyphens or other content.
    dewrapped=re.sub(r'(?<=\w)-[ \t]*\r?\n[ \t]*(?=\w)', '', page)
    return normalized_text(quote) in normalized_text(page) or normalized_text(quote) in normalized_text(dewrapped)


def validate_paper_support(value, pages):
    """Check literal support; semantic entailment remains an independent review."""
    for name, choice in value['method_settings']['paper_choices'].items():
        if choice['status'] != 'explicit':
            continue
        support = choice['support']
        page = support['page']
        if page > len(pages) or not quote_matches(support['quote'], pages[page - 1]):
            raise ValueError(f'Explicit paper choice {name!r} has no matching quote on PDF page {page}')
    return value


def paper_discrepancies(branch):
    rows = []
    for review in (branch.get('review', {}), branch.get('training_review', {})):
        for row in review.get('paper_discrepancies', []):
            if row not in rows:
                rows.append(row)
    return rows


def describe_reference(comparison, author):
    return {**comparison,
            'reference_scope': 'author repository implementation under shared experimental controls; paper fidelity is assessed separately',
            'reference_paper_discrepancies': paper_discrepancies(author)}
