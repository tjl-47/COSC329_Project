# Imports
import argparse
import pandas as pd
from contextlib import redirect_stdout
from pathlib import Path

# OULAD tables used for outcomes, course timing, assessments, and engagement.
FILE_NAMES = [
    'studentInfo.csv',
    'studentAssessment.csv',
    'assessments.csv',
    'studentVle.csv',
    'vle.csv',
    'courses.csv',
]

# Function to print section heading
def print_title(title):
    print(f'\n{'=' * 20} {title} {'=' * 20}')

# Function to return columns that contain missing values and their percentages
def missing_summary(df):
    missing = df.isna().sum()
    percentage = df.isna().mean() * 100
    return pd.DataFrame({
        'missing_count': missing,
        'missing_percent': percentage.round(2),
    }).query('missing_count > 0').sort_values('missing_percent', ascending=False)

# Function to print the counts and percentages for a category column
def print_categorical_distribution(df, column, max_rows=15):
    '''Print the counts and percentages for a categorical column.'''
    print(f'\n{column}:')
    counts = df[column].value_counts(dropna=False).head(max_rows)
    percentages = df[column].value_counts(normalize=True, dropna=False).head(max_rows) * 100
    print(pd.DataFrame({
        'count': counts,
        'percent': percentages.round(2),
    }).to_string())


def load_datasets(data_path):
    '''Load every required OULAD CSV file into a dictionary keyed by table name.'''
    datasets = {}

    for file_name in FILE_NAMES:
        file_path = data_path / file_name
        if not file_path.exists():
            raise FileNotFoundError(f'Missing OULAD file: {file_path}')

        name = file_name.replace('.csv', '')
        datasets[name] = pd.read_csv(file_path)
        print(f'Loaded {file_name}: {datasets[name].shape}')

    return datasets


def explore_table(name, df):
    '''Describe one table's structure, content, missing values, and unique values.'''
    print_title(name)
    print(f'Shape: {df.shape[0]:,} rows x {df.shape[1]} columns')

    print('\nColumns and types:')
    print(pd.DataFrame({
        'column': df.columns,
        'dtype': df.dtypes.astype(str).values,
    }).to_string(index=False))

    print('\nFirst five rows:')
    print(df.head().to_string())

    missing = missing_summary(df)
    print('\nMissing values:')
    print(missing.to_string() if not missing.empty else 'None')

    duplicate_count = int(df.duplicated().sum())
    print(f'\nDuplicate rows: {duplicate_count:,}')

    print('\nUnique values:')
    print(df.nunique(dropna=True).sort_values(ascending=False).to_string())


def explore_oulad(datasets):
    '''Summarize outcomes, courses, assessments, and VLE activity.'''
    student_info = datasets['studentInfo']
    student_assessment = datasets['studentAssessment']
    assessments = datasets['assessments']
    student_vle = datasets['studentVle']
    vle = datasets['vle']
    courses = datasets['courses']

    print_title('Dataset-level overview')
    print(f'Unique students: {student_info['id_student'].nunique():,}')
    print(
        'Student-course registrations: '
        f'{len(student_info):,}'
    )
    print(
        'Unique module/presentation combinations: '
        f'{student_info[['code_module', 'code_presentation']].drop_duplicates().shape[0]:,}'
    )

    # Course and presentation distributions show which student populations are represented.
    print_categorical_distribution(student_info, 'code_module')
    print_categorical_distribution(student_info, 'code_presentation')

    # This is the final student outcome distribution used to assess class balance.
    print_categorical_distribution(student_info, 'final_result')

    print('\nStudent-course outcome percentages:')
    outcome_counts = student_info['final_result'].value_counts()
    outcome_percentages = student_info['final_result'].value_counts(normalize=True) * 100
    print(pd.DataFrame({
        'count': outcome_counts,
        'percent': outcome_percentages.round(2),
    }).to_string())

    print_title('Assessment exploration')
    # Add assessment type and submission date metadata to each student assessment.
    assessment_details = student_assessment.merge(
        assessments,
        on='id_assessment',
        how='left',
        validate='many_to_one',
    )
    print(f'Student-assessment records: {len(assessment_details):,}')
    print(
        f'Assessments with no matching assessment metadata: '
        f'{assessment_details['code_module'].isna().sum():,}'
    )

    # Compare assessment types and identify score distribution or missing-score concerns.
    print_categorical_distribution(assessment_details, 'assessment_type')
    print(
        '\nSubmitted-assessment score summary:'
        '\n'
        f'{assessment_details['score'].describe(percentiles=[.25, .5, .75]).round(2).to_string()}'
    )

    print(
        '\nMissing scores: '
        f'{assessment_details['score'].isna().sum():,}'
    )
    print(
        'Banked assessments: '
        f'{assessment_details['is_banked'].fillna(0).sum():,}'
    )

    print_title('VLE exploration')
    # Attach activity_type to each click record through its VLE site identifier.
    vle_join = student_vle.merge(
        vle,
        on=['id_site', 'code_module', 'code_presentation'],
        how='left',
        validate='many_to_one',
    )
    print(f'Student-VLE activity records: {len(vle_join):,}')
    print(
        'VLE records with no matching resource metadata: '
        f'{vle_join['activity_type'].isna().sum():,}'
    )

    # Activity type indicates whether the engagement was a resource, forum, quiz, or another page.
    print_categorical_distribution(vle_join, 'activity_type')
    print(
        '\nClicks per activity record:'
        '\n'
        f'{vle_join['sum_click'].describe(percentiles=[.25, .5, .75]).round(2).to_string()}'
    )

    # Collapse detailed click records into student-level course engagement features.
    student_vle_summary = vle_join.groupby(
        ['code_module', 'code_presentation', 'id_student'],
        as_index=False,
    ).agg(
        total_clicks=('sum_click', 'sum'),
        active_days=('date', 'nunique'),
        distinct_resources=('id_site', 'nunique'),
    )
    print('\nStudent-level VLE engagement summary:')
    print(student_vle_summary[[
        'total_clicks',
        'active_days',
        'distinct_resources',
    ]].describe(percentiles=[.25, .5, .75]).round(2).to_string())

    print_title('Course and presentation coverage')
    # Presentation length is important when comparing activities at the midterm cutoff.
    print(
        courses[[
            'code_module',
            'code_presentation',
            'module_presentation_length',
        ]]
        .sort_values(['code_module', 'code_presentation'])
        .to_string(index=False)
    )

    print_title('Key join coverage')
    # Tuples preserve the module and presentation along with the student ID during join checks.
    student_keys = set(
        zip(
            student_info['code_module'],
            student_info['code_presentation'],
            student_info['id_student'],
        )
    )
    vle_keys = set(
        zip(
            student_vle['code_module'],
            student_vle['code_presentation'],
            student_vle['id_student'],
        )
    )

    print(
        f'Student records missing VLE activity: '
        f'{len(student_keys - vle_keys):,}'
    )


def main():
    # Use the repository's data/raw folder unless the user supplies another path.
    project_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description='Explore the Open University Learning Analytics Dataset.'
    )
    parser.add_argument(
        'data_path',
        nargs='?',
        type=Path,
        default=project_dir / 'data' / 'raw',
        help='Folder containing the OULAD CSV files.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=project_dir / 'database_exploration.txt',
        help='Text file that receives the exploration report.',
    )
    args = parser.parse_args()

    data_path = args.data_path.resolve()
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Redirect every print() call to the report file. This keeps the existing
    # exploration functions unchanged while replacing console output with text
    # file output.
    with output_path.open('w', encoding='utf-8') as report_file:
        with redirect_stdout(report_file):
            print(f'OULAD data folder: {data_path}')

            datasets = load_datasets(data_path)

            for name, df in datasets.items():
                explore_table(name, df)

            explore_oulad(datasets)


if __name__ == '__main__':
    main()
