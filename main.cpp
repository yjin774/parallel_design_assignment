#include <iostream>
#include <vector>
#include <cmath>
#include <omp.h>
#include <chrono>
#include <iomanip>
#include <string>
#include <sstream> // Added to format numbers as strings

using namespace std;

// --- MENU TEMPLATE STRUCT ---
template <typename T>
struct MenuTemplate
{
    T menuTitle;
    vector <T> menuOptions;

    void menuTitleTemplate()
    {
        cout << "╔══════════════════════════════════════════════════╗" << endl;
        cout << "║  " << left << setw(46)  << menuTitle << "  ║" << endl;
        cout << "╚══════════════════════════════════════════════════╝" << endl;
    }

    void menuTemplate()
    {
        cout << "╔════════════════════════════════════════════════════════════════╗" << endl;
        cout << "║  " << left << setw(60)  << menuTitle << "  ║" << endl;
        cout << "╠════════════════════════════════════════════════════════════════╣" << endl;

        for(int i = 0 ; i < menuOptions.size() ; i++)
        {
            // Adjusted width to fit the longer result strings
            cout << "║  "<< left << setw(3) << to_string(i+1) << "║  "<<  setw(54)<< menuOptions[i] << "  ║" << endl;
            if(i == menuOptions.size()-1)
            {
                continue;
            }
            cout << "╠════════════════════════════════════════════════════════════════╣" << endl;
        }

        cout << "╚════════════════════════════════════════════════════════════════╝" << endl;
    }

    // confirmDetails is omitted from usage here as it has hardcoded fields not relevant to LU results
    void confirmDetails()
    {
        cout << "\n╔════════════════════════════════════════╗" << endl;
        cout << "║  " << left << setw(36)  << menuTitle << "  ║" << endl;
        cout << "╠════════════════════════════════════════╣" << endl;

        for(int i = 0 ; i < menuOptions.size() ; i++)
        {
            if(i == 0) cout << "║  " << "USERNAME  ║  " << left << setw(23) << menuOptions[i] << "  ║" << endl;
            else if(i == 1) cout << "║  " << "PASSWORD  ║  " << left << setw(23) << menuOptions[i] << "  ║" << endl;
            else if(i == 2) cout << "║  " << "NICKNAME  ║  " << left << setw(23) << menuOptions[i] << "  ║" << endl;
            else if(i == 3) cout << "║ " << "CONTACT NO ║  " << left << setw(23) << menuOptions[i] << "  ║" << endl;
            else if(i == 4) cout << "║    " << "EMAIL     ║  " << left << setw(23) << menuOptions[i] << "  ║" << endl;
        }

        cout << "╚════════════════════════════════════════╝" << endl;
    }
};

// --- HELPER FUNCTIONS ---

// Function to initialize a matrix with random values
void initializeMatrix(vector<vector<double>>& matrix, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            // Generate values between 1 and 10 to avoid stability issues
            matrix[i][j] = (rand() % 10) + 1; 
        }
        // Make matrix diagonally dominant to ensure invertibility
        matrix[i][i] += n * 2; 
    }
}

// --- SERIAL IMPLEMENTATION ---
void luDecompositionSerial(int n, const vector<vector<double>>& A, 
                           vector<vector<double>>& L, vector<vector<double>>& U) {
    // Initialize L and U
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (i == j) L[i][j] = 1.0;
            else L[i][j] = 0.0;
            U[i][j] = 0.0;
        }
    }

    for (int i = 0; i < n; i++) {
        // Upper Triangular
        for (int k = i; k < n; k++) {
            double sum = 0.0;
            for (int j = 0; j < i; j++)
                sum += (L[i][j] * U[j][k]);
            U[i][k] = A[i][k] - sum;
        }

        // Lower Triangular
        for (int k = i + 1; k < n; k++) {
            double sum = 0.0;
            for (int j = 0; j < i; j++)
                sum += (L[k][j] * U[j][i]);
            L[k][i] = (A[k][i] - sum) / U[i][i];
        }
    }
}

// --- PARALLEL IMPLEMENTATION (OpenMP) ---
void luDecompositionParallel(int n, const vector<vector<double>>& A, 
                             vector<vector<double>>& L, vector<vector<double>>& U) {
    // Initialize L and U
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (i == j) L[i][j] = 1.0;
            else L[i][j] = 0.0;
            U[i][j] = 0.0;
        }
    }

    for (int i = 0; i < n; i++) {
        // Upper Triangular
        #pragma omp parallel for schedule(dynamic)
        for (int k = i; k < n; k++) {
            double sum = 0.0;
            for (int j = 0; j < i; j++)
                sum += (L[i][j] * U[j][k]);
            U[i][k] = A[i][k] - sum;
        }

        // Lower Triangular
        #pragma omp parallel for schedule(dynamic)
        for (int k = i + 1; k < n; k++) {
            double sum = 0.0;
            for (int j = 0; j < i; j++)
                sum += (L[k][j] * U[j][i]);
            L[k][i] = (A[k][i] - sum) / U[i][i];
        }
    }
}

int main() {
    // Display Header using MenuTemplate
    MenuTemplate<string> headerMenu;
    headerMenu.menuTitle = "LU Decomposition Analysis";
    headerMenu.menuTitleTemplate();

    int n;
    cout << "\n>> Enter Matrix Size (N): ";
    cin >> n;
    cout << endl;

    // Data Structures
    vector<vector<double>> A(n, vector<double>(n));
    vector<vector<double>> L_serial(n, vector<double>(n));
    vector<vector<double>> U_serial(n, vector<double>(n));
    vector<vector<double>> L_parallel(n, vector<double>(n));
    vector<vector<double>> U_parallel(n, vector<double>(n));

    srand(42); // Seed for reproducibility
    initializeMatrix(A, n);

    cout << "Initializing Matrix (" << n << "x" << n << ")..." << endl;
    cout << "Running Serial Baseline..." << endl;

    // --- RUN SERIAL ONCE (BASELINE) ---
    double start_serial = omp_get_wtime();
    luDecompositionSerial(n, A, L_serial, U_serial);
    double end_serial = omp_get_wtime();
    double time_serial = end_serial - start_serial;

    cout << "Serial Completed. Starting Parallel Benchmarks...\n" << endl;

    // --- RUN PARALLEL FOR THREADS 1, 2, 4, 8, 16 ---
    // We iterate through this list and create a separate table for each
    vector<int> thread_counts = {1, 2, 4, 8, 16};
    
    for (int threads : thread_counts) {
        // Set the specific number of threads for this iteration
        omp_set_num_threads(threads);

        double start_parallel = omp_get_wtime();
        luDecompositionParallel(n, A, L_parallel, U_parallel);
        double end_parallel = omp_get_wtime();
        double time_parallel = end_parallel - start_parallel;

        // Calculate Metrics
        double speedup = time_serial / time_parallel;
        double efficiency = speedup / threads;

        // Prepare the Table Content
        vector<string> resultOptions;
        stringstream ss;

        // 1. Matrix Init
        ss << "Matrix initialized: " << n << "x" << n;
        resultOptions.push_back(ss.str());
        ss.str(""); 

        // 2. Serial Time
        ss << fixed << setprecision(6) << "Serial Time:   " << time_serial << " s";
        resultOptions.push_back(ss.str());
        ss.str("");

        // 3. Parallel Time
        ss << fixed << setprecision(6) << "Parallel Time: " << time_parallel << " s";
        resultOptions.push_back(ss.str());
        ss.str("");

        // 4. Threads Used
        ss << "Threads used:  " << threads;
        resultOptions.push_back(ss.str());
        ss.str("");

        // 5. Speedup
        ss << fixed << setprecision(2) << "Speedup:       " << speedup << "x";
        resultOptions.push_back(ss.str());
        ss.str("");

        // 6. Efficiency
        ss << fixed << setprecision(2) << "Efficiency:    " << efficiency * 100 << "%";
        resultOptions.push_back(ss.str());
        ss.str("");

        // Display Table for THIS thread count
        MenuTemplate<string> resultMenu;
        
        // Create a unique title for each table
        ss << "Results for " << threads << " Thread(s)";
        resultMenu.menuTitle = ss.str();
        ss.str("");
        
        resultMenu.menuOptions = resultOptions;
        resultMenu.menuTemplate();
        
        // Add spacing between tables
        cout << endl;
    }

    return 0;
}